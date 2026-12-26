#![recursion_limit = "256"]
use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{Zero,One,ToPrimitive};
use serde_json::{Value,json};
use sha2::{Sha256,Digest};
use std::{fs,path::Path,time::Instant};
mod numeric;
type R<T> = Result<T,String>;
const ONNX:&str="cc46c45e5ee7a0a5df433d31b19089cebe2ae64aeb6a0dc7ec47e51818368bf7";
const DYN:&str="3d5faa33665c90578e08949f322d74903349d8b24406423c0009b3d1b97af4e9";
const SPEC:&str="62c48ea2142f3dd32f9507de058ed55fb2f5542ed0a4886951129dfda6cc45be";
fn q(n:i64,d:i64)->Q{Q::new(n.into(),d.into())}
fn parse(s:&str)->R<Q>{
    let (a,b)=s.split_once('/').unwrap_or((s,"1"));
    let n=a.parse::<BigInt>().map_err(|_|"numerator")?;
    let d=b.parse::<BigInt>().map_err(|_|"denominator")?;
    if d<=BigInt::zero(){return Err("nonpositive denominator".into())}
    Ok(Q::new(n,d))
}
fn hash(b:&[u8])->String{format!("{:x}",Sha256::digest(b))}
fn pin(b:&[u8],h:&str)->R<()> {if hash(b)!=h{Err("model/hash mismatch".into())}else{Ok(())}}
#[derive(Clone,Debug)]struct Box4{l:[Q;4],h:[Q;4]}
fn root()->Box4{Box4{l:[q(70,1),q(70,1),q(-7,25),q(-7,25)],h:[q(106,1),q(106,1),q(7,25),q(7,25)]}}
fn volume(b:&Box4)->Q{(0..4).map(|i|&b.h[i]-&b.l[i]).product()}
fn overlap(a:&Box4,b:&Box4)->bool{(0..4).all(|i| a.l[i]<b.h[i]&&b.l[i]<a.h[i])}
fn partition(boxes:&[Box4])->R<Q>{
    let r=root();let mut sum=Q::zero();
    for (i,b) in boxes.iter().enumerate(){
        if (0..4).any(|k|b.l[k]<r.l[k]||b.h[k]>r.h[k]||b.l[k]>=b.h[k]){return Err(format!("outside/empty leaf {i}"))}
        for (j,c) in boxes[..i].iter().enumerate(){if overlap(b,c){return Err(format!("overlap {j}/{i}"))}}
        sum+=volume(b);
    }
    if sum!=volume(&r){return Err("volume gap".into())}
    Ok(sum)
}
fn read_boxes(v:&Value)->R<Vec<Box4>>{
    v["safe"].as_array().ok_or("safe array")?.iter().map(|r|{
        let a=r["box"].as_array().ok_or("box array")?;
        if a.len()!=2{return Err("box dimension".into())}
        let mut sides=Vec::new();
        for s in a{
            let z=s.as_array().ok_or("side array")?;
            if z.len()!=4{return Err("dimension".into())}
            sides.push(z.iter().map(|x|parse(x.as_str().ok_or("rational string")?)).collect::<R<Vec<Q>>>()?);
        }
        Ok(Box4{l:sides[0].clone().try_into().unwrap(),h:sides[1].clone().try_into().unwrap()})
    }).collect()
}
fn run()->R<()>{
    let start=Instant::now();
    let src=Path::new("../upstream-2026/benchmarks/Docking");
    let raw=fs::read(src.join("model.onnx")).map_err(|e|e.to_string())?;
    pin(&raw,ONNX)?;
    pin(&fs::read(src.join("dynamics.m")).map_err(|e|e.to_string())?,DYN)?;
    pin(&fs::read(src.join("specification.txt")).map_err(|e|e.to_string())?,SPEC)?;
    let (ops,offset)=numeric::model(&raw)?;
    let input=fs::read("../certified-core-phase3-resume1/results.json").map_err(|e|e.to_string())?;
    let v:Value=serde_json::from_slice(&input).map_err(|e|e.to_string())?;
    let boxes=read_boxes(&v)?;let total=partition(&boxes)?;
    let e=q(1,1_000_000_000_000);
    let mut gap=boxes.clone();gap[0].h[0]-=&e;
    let gaperr=partition(&gap).unwrap_err();assert_eq!(gaperr,"volume gap");
    let mut coll=boxes.clone();let mut pair=None;
    'search:for(i,a)in boxes.iter().enumerate(){for b in &boxes{for k in 0..4{if a.h[k]==b.l[k]&&a.h[k]<root().h[k]&&(0..4).filter(|x|*x!=k).all(|x|a.l[x]<b.h[x]&&b.l[x]<a.h[x]){pair=Some((i,k));break 'search}}}}
    let(i,k)=pair.ok_or("no adjacent pair")?;coll[i].h[k]+=&e;
    let collerr=partition(&coll).unwrap_err();assert!(collerr.starts_with("overlap"));
    let mut altered=raw.clone();altered[offset]^=1;
    let hasherr=pin(&altered,ONNX).unwrap_err();
    let mut outside=boxes.clone();let mut extra=boxes[0].clone();extra.l[2]=q(-29,100);outside.push(extra);
    let outerr=partition(&outside).unwrap_err();assert!(outerr.starts_with("outside"));
    let fact=|n:i64| (1..=n).map(BigInt::from).product::<BigInt>();
    assert!(Q::new(2.into(),fact(21))<Q::from_float(4e-20).unwrap());
    assert!(Q::new(2.into(),fact(19))<Q::from_float(2e-17).unwrap());
    assert!(q(2,1)*q(7071067811865475,10_000_000_000_000_000).pow(2)<=Q::one());
    use rayon::prelude::*;
    pin(&input,"19aac8e4981f335f2724b43c558cdab1ad363b5279026fa6f5613e8804cb28a3")?;
    let prior=fs::read("../orbit-engine-phase-a/results.json").map_err(|e|e.to_string())?;
    let refin=fs::read("../orbit-engine-phase-a/refinement-results.json").map_err(|e|e.to_string())?;
    pin(&prior,"9aa90208bed5c6e0d5a75f93e10a67d05210fbdea49c829b8a5e96b771c23316")?;
    pin(&refin,"17988e1e8afbadb40fd084130e08a8f7ee9dabc0106bc982f6b3b79cb325924b")?;
    let p:Value=serde_json::from_slice(&prior).map_err(|e|e.to_string())?;
    let r:Value=serde_json::from_slice(&refin).map_err(|e|e.to_string())?;
    let mut final_boxes=Vec::new();
    for (i,b) in boxes.iter().enumerate(){if p["rows"][i]["all_safe"].as_bool()==Some(true){final_boxes.push(b.clone())}}
    for rec in r["records"].as_array().ok_or("refinement records")?{if rec["kind"].as_str()==Some("safe"){
        final_boxes.push(read_boxes(&json!({"safe":[{"box":rec["box"]}]}))?.pop().ok_or("box")?);
    }}
    assert_eq!(final_boxes.len(),163);assert_eq!(partition(&final_boxes)?,total);
    let boxes=final_boxes;
    let mats=numeric::slabs();let end=numeric::endpoint();
    let threads=std::thread::available_parallelism().map(|n|n.get()).unwrap_or(1).min(16);
    let pool=rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e|e.to_string())?;
    use std::collections::{VecDeque,BTreeMap};
    #[derive(Clone)]
    struct Node{root:usize,path:String,b:Box4}
    struct Rec{n:Node,kind:&'static str,axis:Option<usize>,a:Option<Vec<bool>>,b:Option<Vec<bool>>}
    fn divide(n:&Node,k:usize)->(Node,Node){
        let mid=(&n.b.l[k]+&n.b.h[k])/q(2,1);
        let mut a=n.clone();let mut b=n.clone();
        a.path.push('0');b.path.push('1');a.b.h[k]=mid.clone();b.b.l[k]=mid;(a,b)
    }
    fn passed(a:&[bool],b:&[bool])->bool{assert_eq!(a.len(),20);assert_eq!(b.len(),20);a.iter().zip(b).all(|(x,y)|*x||*y)}
    fn mask(v:&Value)->Vec<bool>{v.as_array().unwrap().iter().map(|x|x.as_bool().unwrap()).collect()}
    fn enc(b:&Box4)->Value{json!([b.l.iter().map(ToString::to_string).collect::<Vec<_>>(),b.h.iter().map(ToString::to_string).collect::<Vec<_>>()])}
    fn save(path:&str,v:&Value)->R<()>{
        use std::io::Write;
        let f=fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(|e|e.to_string())?;
        let mut w=std::io::BufWriter::new(f);serde_json::to_writer(&mut w,v).map_err(|e|e.to_string())?;
        w.flush().map_err(|e|e.to_string())?;Ok(())
    }
    let checkpoint=fs::read("../orbit-engine-adaptive-2s/results.json").map_err(|e|e.to_string())?;
    pin(&checkpoint,"2e8212629a6a11be5e0e887286fa5ee2a3426fe9e5280c994df57a8ee5d46c16")?;
    let cp:Value=serde_json::from_slice(&checkpoint).map_err(|e|e.to_string())?;
    assert_eq!(cp["decision"],"SAFE_2S_CONDITIONAL");assert_eq!(cp["pending_leaves"],0);
    let mut incoming=Vec::new();
    for r in cp["records"].as_array().unwrap(){
        if r["kind"]=="safe"{
            assert!(passed(&mask(&r["carry_mask"]),&mask(&r["reset_mask"])));
            let b=read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().ok_or("box")?;
            let i=r["root"].as_u64().unwrap() as usize;
            assert!((0..4).all(|k|boxes[i].l[k]<=b.l[k]&&b.h[k]<=boxes[i].h[k]));
            incoming.push(b);
        }
    }
    assert_eq!(incoming.len(),870);assert_eq!(partition(&incoming)?,total);
    let widths:Vec<Q>=(0..4).map(|i|&root().h[i]-&root().l[i]).collect();
    let axis=|b:&Box4|{
        let mut k=2;let mut w=(&b.h[k]-&b.l[k])/&widths[k];
        for j in [3,0,1]{let v=(&b.h[j]-&b.l[j])/&widths[j];if v>w{k=j;w=v}}
        k
    };
    let bytes=fs::read("../orbit-engine-layer3-resume1/layer-3s.json").map_err(|e|e.to_string())?;
    pin(&bytes,"9e7a21221daf91ab922b47883cc2d05c757c1f72a9b157c251939b2497911fea")?;
    let old:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
    assert_eq!(old["summary"]["decision"],"SAFE_3S_CONDITIONAL");
    assert_eq!(old["initial_boxes"],json!(incoming.iter().map(enc).collect::<Vec<_>>()));
    let mut base=Vec::new();
    for r in old["records"].as_array().unwrap(){
        assert_ne!(r["kind"],"pending");
        if r["kind"]=="safe"{
            assert!(passed(&mask(&r["carry_mask"]),&mask(&r["reset_mask"])));
            let b=read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap();
            let i=r["root"].as_u64().unwrap() as usize;
            assert!((0..4).all(|j|incoming[i].l[j]<=b.l[j]&&b.h[j]<=incoming[i].h[j]));
            base.push(b);
        }
    }
    assert_eq!(base.len(),2222);assert_eq!(partition(&base)?,total);
    struct Entry{n:Node,kind:&'static str,axis:Option<usize>,mask:Option<Vec<Option<u8>>>}
    fn pass(m:&[Option<u8>])->bool{assert_eq!(m.len(),20);m.iter().all(|v|matches!(v,Some(1..=6)))}
    let cp4=fs::read("../orbit-engine-layer4-resume1/layer-4s.json").map_err(|e|e.to_string())?;
    pin(&cp4,"40c827849e0a004705650eecb200bea71ca1b32a7d68f7930cba963b1e889394")?;
    let old4:Value=serde_json::from_slice(&cp4).map_err(|e|e.to_string())?;
    assert_eq!(old4["initial_boxes"],json!(base.iter().map(enc).collect::<Vec<_>>()));
    let mut records=Vec::new();let mut pending=Vec::new();
    for r in old4["records"].as_array().unwrap(){
        let n=Node{root:r["root"].as_u64().unwrap() as usize,path:r["path"].as_str().unwrap().to_owned(),b:read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap()};
        let kind=match r["kind"].as_str(){Some("safe")=>"safe",Some("split")=>"split",Some("pending")=>"pending",_=>return Err("kind".into())};
        let axis=r["axis"].as_u64().map(|v|v as usize);
        let mask:Option<Vec<Option<u8>>>=serde_json::from_value(r["mask"].clone()).map_err(|e|e.to_string())?;
        if kind=="pending"{assert!(axis.is_none()&&mask.is_none());pending.push(n.clone())}
        records.push(Entry{n,kind,axis,mask});
    }
    let mut map=BTreeMap::new();for(i,r)in records.iter().enumerate(){assert!(map.insert((r.n.root,r.n.path.clone()),i).is_none())}
    let mut todo:Vec<_>=base.iter().enumerate().map(|(i,b)|Node{root:i,path:String::new(),b:b.clone()}).collect();
    let mut sv=Q::zero();let mut pv=Q::zero();let mut sc=0;let mut pc=0;let mut splits=0;
    while let Some(n)=todo.pop(){
        let r=&records[map.remove(&(n.root,n.path.clone())).ok_or("missing node")?];
        assert_eq!(n.b.l,r.n.b.l);assert_eq!(n.b.h,r.n.b.h);assert!((0..4).all(|j|n.b.l[j]<n.b.h[j]));
        match r.kind{
            "safe"=>{assert!(pass(r.mask.as_ref().unwrap()));sv+=volume(&n.b);sc+=1},
            "pending"=>{assert!(r.mask.is_none());pv+=volume(&n.b);pc+=1},
            "split"=>{assert!(!pass(r.mask.as_ref().unwrap()));let k=r.axis.unwrap();assert!(k<4);let(a,b)=divide(&n,k);assert_eq!(volume(&a.b)+volume(&b.b),volume(&n.b));todo.push(a);todo.push(b);splits+=1},
            _=>return Err("invalid kind".into())
        }
    }
    assert!(map.is_empty());assert_eq!(&sv+&pv,total);assert_eq!(sv,total);
    assert_eq!(pc,0);assert_eq!(sc,3305);assert_eq!(splits,1083);
    let final_boxes:Vec<_>=records.iter().filter(|r|r.kind=="safe").map(|r|r.n.b.clone()).collect();
    assert_eq!(final_boxes.len(),3305);
    let tests=numeric::directional_tests();
    let base=final_boxes;
    struct E{n:Node,kind:&'static str,axis:Option<usize>,mask:Option<Vec<Option<u8>>>,score:Option<[f64;4]>}
    fn ok(m:&[Option<u8>])->bool{assert_eq!(m.len(),20);m.iter().all(|v|matches!(v,Some(1..=4)))}
    let cp5=fs::read("../orbit-engine-layer5-resume3/layer-5s.json").map_err(|e|e.to_string())?;
    pin(&cp5,"90baa562c1a06a8d9955b7946ce663e92800472773e9b82f986b6a54ee9d442d")?;
    let old5:Value=serde_json::from_slice(&cp5).map_err(|e|e.to_string())?;
    assert_eq!(old5["initial_boxes"],json!(base.iter().map(enc).collect::<Vec<_>>()));
    let mut rec:Vec<E>=Vec::new();let mut children=Vec::new();let mut roots=Vec::new();
    let mut child_keys=std::collections::BTreeSet::new();
    for r in old5["records"].as_array().unwrap(){
        let n=Node{root:r["root"].as_u64().unwrap() as usize,path:r["path"].as_str().unwrap().to_owned(),b:read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap()};
        let kind=match r["kind"].as_str(){Some("safe")=>"safe",Some("split")=>"split",Some("pending")=>"pending",_=>return Err("kind".into())};
        let axis=r["axis"].as_u64().map(|v|v as usize);
        let mask:Option<Vec<Option<u8>>>=serde_json::from_value(r["mask"].clone()).map_err(|e|e.to_string())?;
        let score:Option<[f64;4]>=serde_json::from_value(r["score"].clone()).map_err(|e|e.to_string())?;
        if kind=="pending"{
            assert!(axis.is_none()&&mask.is_none()&&score.is_none());
            if n.path.is_empty(){roots.push(n.clone())}else{assert!(!n.path.is_empty());child_keys.insert((n.root,n.path.clone()));children.push(n.clone())}
        }
        rec.push(E{n,kind,axis,mask,score});
    }
    assert_eq!((children.len(),roots.len()),(0,0));
    fn audit(base:&[Box4],rec:&[E],total:&Q)->R<(Q,Q,usize,usize,usize,usize)>{
        let mut map=BTreeMap::new();for(i,r)in rec.iter().enumerate(){assert!(map.insert((r.n.root,r.n.path.clone()),i).is_none())}
        let mut todo:Vec<_>=base.iter().enumerate().map(|(i,b)|Node{root:i,path:String::new(),b:b.clone()}).collect();
        let mut sv=Q::zero();let mut pv=Q::zero();let mut safe=0usize;let mut splits=0usize;let mut pending=0usize;let mut depth=0usize;
        while let Some(n)=todo.pop(){
            let r=&rec[map.remove(&(n.root,n.path.clone())).ok_or("missing node")?];
            assert_eq!(r.n.b.l,n.b.l);assert_eq!(r.n.b.h,n.b.h);assert!((0..4).all(|j|n.b.l[j]<n.b.h[j]));
            match r.kind{
                "safe"=>{assert!(ok(r.mask.as_ref().unwrap())&&r.axis.is_none());sv+=volume(&n.b);safe+=1;depth=depth.max(n.path.len())},
                "pending"=>{assert!(r.mask.is_none()&&r.axis.is_none());pv+=volume(&n.b);pending+=1;depth=depth.max(n.path.len())},
                "split"=>{assert!(!ok(r.mask.as_ref().unwrap()));let k=r.axis.unwrap();assert!(k<4);let(a,b)=divide(&n,k);assert_eq!(volume(&a.b)+volume(&b.b),volume(&n.b));todo.push(a);todo.push(b);splits+=1},
                _=>return Err("kind".into())
            }
        }
        assert!(map.is_empty());assert_eq!(&sv+&pv,*total);assert_eq!(safe+pending,base.len()+splits);
        Ok((sv,pv,safe,pending,splits,depth))
    }
    let(prior_sv,prior_pv,ps,pp,px,_)=audit(&base,&rec,&total)?;
    assert_eq!((ps,pp,px),(4173,0,868));assert_eq!(prior_sv,total);assert!(prior_pv.is_zero());
    let base:Vec<_>=rec.iter().filter(|r|r.kind=="safe").map(|r|r.n.b.clone()).collect();
    let cp6=fs::read("../orbit-engine-layer6-resume13/layer-6s.json").map_err(|e|e.to_string())?;
    pin(&cp6,"e8c7b34cdb4c8a6ac5b6b5a2d4a8e3367f546f083ff98f2c3d33dccd39bad69e")?;
    let d:Value=serde_json::from_slice(&cp6).map_err(|e|e.to_string())?;
    assert_eq!(d["initial_boxes"],json!(base.iter().map(enc).collect::<Vec<_>>()));
    let mut rec:Vec<E>=Vec::new();let mut children=Vec::new();let mut roots=Vec::new();
    let mut child_keys=std::collections::BTreeSet::new();
    for r in d["records"].as_array().unwrap(){
        let n=Node{root:r["root"].as_u64().unwrap() as usize,path:r["path"].as_str().unwrap().to_owned(),b:read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap()};
        let kind=match r["kind"].as_str(){Some("safe")=>"safe",Some("split")=>"split",Some("pending")=>"pending",_=>return Err("kind".into())};
        let axis=r["axis"].as_u64().map(|v|v as usize);
        let mask:Option<Vec<Option<u8>>>=serde_json::from_value(r["mask"].clone()).map_err(|e|e.to_string())?;
        let score:Option<[f64;4]>=serde_json::from_value(r["score"].clone()).map_err(|e|e.to_string())?;
        if kind=="pending"{assert!(axis.is_none()&&mask.is_none()&&score.is_none());if n.path.is_empty(){roots.push(n.clone())}else{assert!(!n.path.is_empty());child_keys.insert((n.root,n.path.clone()));children.push(n.clone())}}
        rec.push(E{n,kind,axis,mask,score});
    }
    assert_eq!((children.len(),roots.len()),(0,0));
    let(sv,pv,sc,pc,sx,_)=audit(&base,&rec,&total)?;
    assert_eq!((sc,pc,sx),(8123,0,3950));assert_eq!(&sv/&total,q(1,1));assert_eq!(&pv/&total,q(0,1));
    
    let all_load=Instant::now();
    let raw_index=fs::read("../orbit-engine-layer7-cache-preflight/cache-index.json").map_err(|e|e.to_string())?;
    pin(&raw_index,"adec27997dd0694c87f639f46347eead228ffb458b2ead88b74cc06fed66c0a4")?;
    let index:Value=serde_json::from_slice(&raw_index).map_err(|e|e.to_string())?;
    assert_eq!(index["layer6_sha256"].as_str().unwrap().to_lowercase(),hash(&cp6));
    assert_eq!(d["summary"]["decision"],"SAFE_6S_CONDITIONAL");assert_eq!(d["summary"]["pending_leaves"],0);
    let key=|r:&Value|(r["root"].as_u64().unwrap() as usize,r["path"].as_str().unwrap().to_owned());
    let safe:BTreeMap<_,_>=d["records"].as_array().unwrap().iter().filter(|r|r["kind"]=="safe").map(|r|(key(r),r)).collect();
    assert_eq!(safe.len(),8123);
    let all_records:BTreeMap<_,_>=d["records"].as_array().unwrap().iter().map(|r|(key(r),r)).collect();
    let ix:BTreeMap<_,_>=index["rows"].as_array().unwrap().iter().map(|r|(key(r),r)).collect();assert_eq!(ix.len(),8123);
    let mut cache=BTreeMap::new();let mut seen=std::collections::BTreeSet::new();
    let mut file_count=0;let mut bytes_count=0usize;
    for m in d["summary"]["cache_manifest"].as_array().unwrap(){
        let name=m["file"].as_str().unwrap();let path=Path::new("../orbit-engine-layer6-resume13").join(name);
        let raw=fs::read(path).map_err(|e|e.to_string())?;pin(&raw,m["sha256"].as_str().unwrap())?;file_count+=1;bytes_count+=raw.len();
        let c:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
        assert_eq!(c["schema"],"orbit-state-bits-v1");assert_eq!(c["layer"],6);assert_eq!(c["model_sha256"],ONNX);assert_eq!(c["prior_sha256"],hash(&cp5));
        let rows=c["rows"].as_array().unwrap();assert_eq!(rows.len(),m["rows"].as_u64().unwrap() as usize);
        for (i,r) in rows.iter().enumerate(){
            let k=key(r);assert!(seen.insert(k.clone()));let f=all_records[&k];assert_eq!(r["box"],f["box"]);assert_eq!(r["mask"],f["mask"]);
            if f["kind"]!="safe"{assert!(r["state"]["t6"].is_null());continue}
            let x=ix[&k];assert_eq!(x["file"],m["file"]);assert_eq!(x["sha256"],m["sha256"]);assert_eq!(x["row"],i);assert_eq!(x["box"],r["box"]);assert_eq!(x["mode"],r["state"]["mode"]);
            let mode=x["mode"].as_str().unwrap();assert!(matches!(mode,"ordinary"|"recurrent"));assert_eq!(mode=="ordinary",r["mask"].as_array().unwrap().iter().all(|v|v==4));
            let s=numeric::load_cached(&r["state"]["t6"])?;
            let b=read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap();
            assert!(cache.insert(k,(b,mode=="ordinary",s,r["state"]["t6"].clone(),r["mask"].clone())).is_none());
        }
    }
    assert_eq!(file_count,318);assert_eq!(seen.len(),12073);assert_eq!(cache.len(),8123);
    let load_s=all_load.elapsed().as_secs_f64();

    // Partial-checkpoint rehearsal. The final production pilot must repeat on the complete Layer7 forest.
    let dir7=Path::new("../orbit-engine-layer7-resume13");
    let raw7=fs::read(dir7.join("layer-7s.json")).map_err(|e|e.to_string())?;
    pin(&raw7,"44debe25b6b98b63873f74ffe8fe16895d42959b66c84a3d5946f9ea3b71b7df")?;
    let audit7=fs::read(dir7.join("structural-audit.json")).map_err(|e|e.to_string())?;
    pin(&audit7,"9ed1a456b2813e7fffa7271de92fbab8ed74cf9e2607d44df54a583751ec40bb")?;
    let audit7:Value=serde_json::from_slice(&audit7).map_err(|e|e.to_string())?;
    assert_eq!(audit7["decision"],"STRUCTURAL_AND_CACHE_FORMAT_PASS");
    let d7:Value=serde_json::from_slice(&raw7).map_err(|e|e.to_string())?;
    assert_eq!(d7["summary"]["pending_leaves"],0);assert_eq!(d7["summary"]["safe_fraction"],"1");assert_eq!(d7["summary"]["decision"],"SAFE_7S_CONDITIONAL");
    let index8=fs::read("../orbit-engine-layer8-cache-preflight/cache-index.json").map_err(|e|e.to_string())?;
    pin(&index8,"f9fcd0df5cb261f83fdaa41a1111fc21d27579ad93445e2a06fa28e255a39efc")?;
    let index8:Value=serde_json::from_slice(&index8).map_err(|e|e.to_string())?;
    assert_eq!(index8["layer7_sha256"].as_str().unwrap().to_lowercase(),hash(&raw7));
    assert_eq!(index8["decision"],"FINAL_CACHE_INDEX_PASS");assert_eq!(index8["volume_fraction"],"1");
    let ix8:BTreeMap<_,_>=index8["rows"].as_array().unwrap().iter().map(|r|(key(r),r)).collect();assert_eq!(ix8.len(),13211);
    let mapping=d7["prior_keys"].as_array().unwrap();assert_eq!(mapping.len(),8123);
    let keys:Vec<_>=mapping.iter().map(key).collect();
    for (i,k) in keys.iter().enumerate(){assert_eq!(d7["initial_boxes"][i],enc(&cache[k].0))}
    assert!(numeric::ring_synthetic());
    let t=Instant::now();
    let records:BTreeMap<_,_>=d7["records"].as_array().unwrap().iter().filter(|r|r["kind"]!="pending").map(|r|(key(r),r)).collect();
    let mut seen7=std::collections::BTreeSet::new();let mut seven=BTreeMap::new();let mut files7=0;let mut bytes7=0;
    for m in d7["summary"]["cache_manifest"].as_array().unwrap(){
        let raw=fs::read(dir7.join(m["file"].as_str().unwrap())).map_err(|e|e.to_string())?;pin(&raw,m["sha256"].as_str().unwrap())?;files7+=1;bytes7+=raw.len();
        let w:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
        assert_eq!(w["schema"],"orbit-state-bits-v2");assert_eq!(w["layer"],7);assert_eq!(w["model_sha256"],ONNX);assert_eq!(w["prior_sha256"],hash(&cp6));
        let wr=w["rows"].as_array().unwrap();assert_eq!(wr.len(),m["rows"].as_u64().unwrap() as usize);
        for (row,r) in wr.iter().enumerate(){
            let k=key(r);assert!(seen7.insert(k.clone()));let f=records[&k];assert_eq!(r["box"],f["box"]);assert_eq!(r["mask"],f["mask"]);
            let is_root=k.1.is_empty();let ordinary=is_root&&cache[&keys[k.0]].1;
            assert_eq!(r["source"],if is_root{"zero_replay"}else{"full_recurrent_replay"});assert_eq!(r["mode"],if ordinary{"ordinary"}else{"recurrent"});
            if f["kind"]=="safe"{
                let b=read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap();
                let ix=ix8[&k];assert_eq!(ix["file"],m["file"]);assert_eq!(ix["sha256"],m["sha256"]);assert_eq!(ix["row"],row);assert_eq!(ix["box"],r["box"]);assert_eq!(ix["mode"],r["mode"]);assert_eq!(ix["source"],r["source"]);let s=numeric::load_cached(&r["t7"])?;
                assert!(seven.insert(k,(b,s,r["t7"].clone(),r["mask"].clone(),if ordinary{0}else if is_root{1}else{2})).is_none());
            }else{assert!(r["t7"].is_null())}
        }
    }
    assert_eq!(seen7.len(),18299);assert_eq!(seven.len(),13211);assert_eq!(files7,444);
    let load7=t.elapsed().as_secs_f64();

    let ring=fs::read("../orbit-engine-layer9-ring-preflight/ring-preflight-results.json").map_err(|e|e.to_string())?;
    pin(&ring,"1f73906133e7d69f4b775a5d46556f65c7a1a37c6c2fb0063dcd517f890d1b96")?;
    assert!(numeric::ring9_synthetic());
    let dir8=Path::new("../orbit-engine-layer8-resume14");
    let raw8=fs::read(dir8.join("layer-8s.json")).map_err(|e|e.to_string())?;
    pin(&raw8,"d89cd52f0683d4bfb3894bcfc0fb50a9bc994d3ed84e2a6312deceb29eef6bfe")?;
    let audit8=fs::read(dir8.join("structural-audit.json")).map_err(|e|e.to_string())?;
    pin(&audit8,"f41b382911fb5cd047b36c73bc5db8efa56ddaf2bc23d032777caa7c5b4bf74f")?;
    let d8:Value=serde_json::from_slice(&raw8).map_err(|e|e.to_string())?;
    assert_eq!(d8["summary"]["pending_leaves"],0);assert_eq!(d8["summary"]["safe_fraction"],"1");assert_eq!(d8["summary"]["decision"],"SAFE_8S_CONDITIONAL");
    let ix9raw=fs::read("../orbit-engine-layer9-final-preparation/cache-index.json").map_err(|e|e.to_string())?;
    pin(&ix9raw,"6ea15352f50ccbc34491fc1ed2b252322dbfb02f9d5ee8e6b35d90d759a6d955")?;
    let ix9doc:Value=serde_json::from_slice(&ix9raw).map_err(|e|e.to_string())?;
    assert_eq!(ix9doc["decision"],"FINAL_CACHE_INDEX_PASS");assert_eq!(ix9doc["layer8_sha256"],hash(&raw8));assert_eq!(ix9doc["audit_sha256"],hash(&audit8));assert_eq!(ix9doc["model_sha256"],ONNX);assert_eq!(ix9doc["volume_fraction"],"1");assert_eq!(ix9doc["states"],18024);assert_eq!(ix9doc["cache_files"],504);
    let ix9:BTreeMap<_,_>=ix9doc["rows"].as_array().unwrap().iter().map(|r|(key(r),r)).collect();assert_eq!(ix9.len(),18024);
    let keys8:Vec<_>=d8["prior_keys"].as_array().unwrap().iter().map(key).collect();
    assert_eq!(keys8.len(),13211);assert_eq!(keys8.iter().collect::<std::collections::BTreeSet<_>>().len(),13211);
    for (i,k) in keys8.iter().enumerate(){assert_eq!(d8["initial_boxes"][i],enc(&seven[k].0))}
    let t=Instant::now();
    let records8:BTreeMap<_,_>=d8["records"].as_array().unwrap().iter().filter(|r|r["kind"]!="pending").map(|r|(key(r),r)).collect();
    let mut seen8=std::collections::BTreeSet::new();let mut eight=BTreeMap::new();let mut files8=0;let mut bytes8=0;
    for m in d8["summary"]["cache_manifest"].as_array().unwrap(){
        let raw=fs::read(dir8.join(m["file"].as_str().unwrap())).map_err(|e|e.to_string())?;pin(&raw,m["sha256"].as_str().unwrap())?;files8+=1;bytes8+=raw.len();
        let w:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
        assert_eq!(w["schema"],"orbit-state-bits-v3");assert_eq!(w["layer"],8);assert_eq!(w["model_sha256"],ONNX);assert_eq!(w["prior_sha256"],hash(&raw7));
        let wr=w["rows"].as_array().unwrap();assert_eq!(wr.len(),m["rows"].as_u64().unwrap() as usize);
        for (row,r) in wr.iter().enumerate(){
            let k=key(r);assert!(seen8.insert(k.clone()));let f=records8[&k];assert_eq!(r["box"],f["box"]);assert_eq!(r["mask"],f["mask"]);
            let is_root=k.1.is_empty();
            assert_eq!(r["source"],if is_root{"zero_replay"}else{"full_recurrent_replay"});assert_eq!(r["mode"],"recurrent");
            if f["kind"]=="safe"{
                let b=read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap();
                let ix=ix9[&k];assert_eq!(ix["file"],m["file"]);assert_eq!(ix["sha256"],m["sha256"]);assert_eq!(ix["row"],row);assert_eq!(ix["box"],r["box"]);assert_eq!(ix["mode"],r["mode"]);assert_eq!(ix["source"],r["source"]);assert_eq!(ix["volume_fraction"],(volume(&b)/&total).to_string());
                let s=numeric::load_cached(&r["t8"])?;
                let stratum=if is_root{seven[&keys8[k.0]].4}else{3};
                assert!(eight.insert(k,(b,s,r["t8"].clone(),r["mask"].clone(),stratum)).is_none());
            }else{assert!(r["t8"].is_null())}
        }
    }
    assert_eq!(seen8.len(),22837);assert_eq!(eight.len(),18024);assert_eq!(files8,504);assert_eq!(eight.values().map(|x|volume(&x.0)).sum::<Q>(),total);
    let load8=t.elapsed().as_secs_f64();

    let pilot_raw=fs::read("../orbit-engine-layer9-zero-replay-pilot/pilot-results.json").map_err(|e|e.to_string())?;
    pin(&pilot_raw,"9562526008b051c948b0665d738cd80367e15f2a3b0964a5644a8789a0ebb987")?;
    let pilot:Value=serde_json::from_slice(&pilot_raw).map_err(|e|e.to_string())?;
    let ps=&pilot["summary"];assert_eq!(ps["decision"],"FINAL_CHECKPOINT_PILOT_BIT_EXACT_PASS");assert_eq!(ps["production_authorized"],true);
    assert_eq!(ps["checkpoint_sha256"],hash(&raw8));assert_eq!(ps["cache_index_sha256"],hash(&ix9raw));assert_eq!(ps["sample_count"],64);assert_eq!(ps["t8_bit_exact"],64);assert_eq!(ps["layer8_mask_exact"],64);assert_eq!(ps["layer9_mask_exact"],64);assert_eq!(ps["score_bits_exact"],64);assert_eq!(ps["all_margin_bits_exact"],1280);assert_eq!(ps["t9_endpoint_exact"],ps["safe"]);assert_eq!(ps["propagated_ring_reference_pass"],64);assert_eq!(ps["propagated_wrong_slot_rejected"],json!([64,64]));assert_eq!(ps["child_replay_count"],16);
    assert_eq!(pilot["children"].as_array().unwrap().len(),16);
    let keys9:Vec<_>=eight.keys().cloned().collect();
    let base:Vec<_>=keys9.iter().map(|k|eight[k].0.clone()).collect();
    assert_eq!(base.iter().map(volume).sum::<Q>(),total);
    let prior_keys:Vec<_>=keys9.iter().map(|k|json!({"root":k.0,"path":k.1})).collect();

    let old_raw=fs::read("../orbit-engine-layer9-resume16/layer-9s.json").map_err(|e|e.to_string())?;
    pin(&old_raw,"e7fc0c6822b966d074f32e5eedbe0f5fa170350e9e8d74d2770da51efa1d3d4d")?;
    let old:Value=serde_json::from_slice(&old_raw).map_err(|e|e.to_string())?;
    assert_eq!(old["initial_boxes"],json!(base.iter().map(enc).collect::<Vec<_>>()));assert_eq!(old["prior_keys"],json!(prior_keys));
    let old_audit=fs::read("../orbit-engine-layer9-resume16/structural-audit.json").map_err(|e|e.to_string())?;
    pin(&old_audit,"c1794fef8e672599ce6efc4ff4561d39064434d4b0d40663089bca61f5636c31")?;
    let mut rec:Vec<E>=Vec::new();let mut roots=Vec::new();let mut children=Vec::new();
    for r in old["records"].as_array().unwrap(){
        let n=Node{root:r["root"].as_u64().unwrap() as usize,path:r["path"].as_str().unwrap().to_owned(),b:read_boxes(&json!({"safe":[{"box":r["box"]}]}))?.pop().unwrap()};
        let kind=match r["kind"].as_str(){Some("safe")=>"safe",Some("split")=>"split",Some("pending")=>"pending",_=>return Err("kind".into())};
        let axis=r["axis"].as_u64().map(|v|v as usize);
        let mask:Option<Vec<Option<u8>>>=serde_json::from_value(r["mask"].clone()).map_err(|e|e.to_string())?;
        let score:Option<[f64;4]>=serde_json::from_value(r["score"].clone()).map_err(|e|e.to_string())?;
        if kind=="pending"{if n.path.is_empty(){roots.push(n.clone())}else{children.push(n.clone())}}
        rec.push(E{n,kind,axis,mask,score});
    }
    let(sv,pv,sc,pc,sx,_)=audit(&base,&rec,&total)?;
    assert_eq!((sc,pc,sx),(22808,24,4808));assert_eq!(&sv/&total,q(16381,16384));assert_eq!(&pv/&total,q(3,16384));
    assert_eq!((roots.len(),children.len()),(0,24));rec.retain(|r|r.kind!="pending");
    roots.sort_by_cached_key(|n|(std::cmp::Reverse(volume(&n.b)),n.root));
    children.sort_by_cached_key(|n|(std::cmp::Reverse(volume(&n.b)),n.root,n.path.clone()));
    let mut queue:VecDeque<_>=roots.into_iter().chain(children).collect();
    let mut manifest=Vec::new();
    for m in old["summary"]["cache_manifest"].as_array().unwrap(){
        let name=m["file"].as_str().unwrap();
        let path=if ["../orbit-engine-layer9/cache-wave-","../orbit-engine-layer9-resume1/cache-wave-","../orbit-engine-layer9-resume2/cache-wave-","../orbit-engine-layer9-resume3/cache-wave-","../orbit-engine-layer9-resume4/cache-wave-","../orbit-engine-layer9-resume5/cache-wave-","../orbit-engine-layer9-resume6/cache-wave-","../orbit-engine-layer9-resume7/cache-wave-","../orbit-engine-layer9-resume8/cache-wave-","../orbit-engine-layer9-resume9/cache-wave-","../orbit-engine-layer9-resume10/cache-wave-","../orbit-engine-layer9-resume11/cache-wave-","../orbit-engine-layer9-resume12/cache-wave-","../orbit-engine-layer9-resume13/cache-wave-","../orbit-engine-layer9-resume14/cache-wave-","../orbit-engine-layer9-resume15/cache-wave-"].iter().any(|p|name.starts_with(p)){name.to_string()}else{assert!(name.starts_with("cache-wave-")&&name.ends_with(".json")&&!name.contains('/')&&!name.contains('\\'));format!("../orbit-engine-layer9-resume16/{name}")};pin(&fs::read(&path).map_err(|e|e.to_string())?,m["sha256"].as_str().unwrap())?;
        manifest.push(json!({"file":path,"sha256":m["sha256"],"rows":m["rows"]}));
    }
    assert_eq!(manifest.len(),576);
    let mut tested=0usize;let mut root_tested=0usize;let mut root_safe=0usize;
    let mut root_test_vol=Q::zero();let mut root_safe_vol=Q::zero();
    let mut waves=0usize;let mut visits=0usize;let mut axes=[0usize;4];let mut fail=[0usize;20];
    let clock=Instant::now();
    while !queue.is_empty()&&tested<8192&&clock.elapsed().as_secs_f64()<220.{
        let sz=32.min(queue.len()).min(8192-tested);let batch:Vec<_>=queue.drain(..sz).collect();
        let eval:Vec<_>=pool.install(||batch.par_iter().map(|n|{
            let s=if n.path.is_empty(){eight[&keys9[n.root]].1}else{numeric::replay8(&ops,&end,&n.b)};
            numeric::ninth_gate(&ops,&mats,&end,s)
        }).collect());
        waves+=1;tested+=sz;let mut rows=Vec::new();
        for(n,(m,g,z))in batch.into_iter().zip(eval){
            visits+=m.iter().filter(|v|v.is_some()).count();let is_root=n.path.is_empty();
            if is_root{root_tested+=1;root_test_vol+=volume(&n.b)}
            let source=if is_root{"zero_replay"}else{"full_recurrent_replay"};
            rows.push(json!({"root":n.root,"path":n.path,"box":enc(&n.b),"mask":m,"source":source,"mode":"recurrent","t9":z}));
            if ok(&m){
                assert!(m.iter().all(|x|matches!(x,Some(1..=3)))&&!z.is_null());
                if is_root{root_safe+=1;root_safe_vol+=volume(&n.b)}
                rec.push(E{n,kind:"safe",axis:None,mask:Some(m),score:None});
            }else{
                assert!(z.is_null());let j=m.iter().position(|x|*x==Some(0)).unwrap();fail[j]+=1;
                assert!(m[..j].iter().all(|x|x.is_none())&&m[j+1..].iter().all(|x|matches!(x,Some(1..=3))));
                let wide=axis(&n.b);let w=(&n.b.h[wide]-&n.b.l[wide])/&widths[wide];let mut a=wide;let mut best=0.;
                for j in [2,3,0,1]{let wi=(&n.b.h[j]-&n.b.l[j])/&widths[j];if wi*q(4,1)>=w&&g[j].is_finite()&&g[j]>best{best=g[j];a=j}}
                axes[a]+=1;let(l,r)=divide(&n,a);rec.push(E{n,kind:"split",axis:Some(a),mask:Some(m),score:Some(g)});queue.push_back(l);queue.push_back(r);
            }
        }
        let name=format!("cache-wave-{waves:03}.json");save(&name,&json!({"schema":"orbit-state-bits-v4","layer":9,"model_sha256":ONNX,"prior_sha256":hash(&raw8),"rows":rows}))?;
        manifest.push(json!({"file":name,"sha256":hash(&fs::read(&name).map_err(|e|e.to_string())?),"rows":sz}));
        if waves%8==0{println!("wave={} tested={} root_tested={} pending={} elapsed={:.3}",waves,tested,root_tested,queue.len(),clock.elapsed().as_secs_f64())}
    }
    let search=clock.elapsed().as_secs_f64();let left=queue.len();let reason=if left==0{"completed"}else if tested>=8192{"node budget"}else{"time budget"};
    for n in queue{rec.push(E{n,kind:"pending",axis:None,mask:None,score:None})}
    let(sv,pv,sc,pc,sx,depth)=audit(&base,&rec,&total)?;assert_eq!(pc,left);assert_eq!(sc+sx,27616+tested);
    let summary=json!({"decision":if pc==0{"SAFE_9S_CONDITIONAL"}else{"UNKNOWN"},"full_verified_horizon_s":if pc==0{9}else{8},"initial_leaves":base.len(),"new_nodes":tested,"safe_leaves":sc,"pending_leaves":pc,"splits":sx,"safe_fraction":(&sv/&total).to_string(),"safe_pct":100.*(&sv/&total).to_f64().unwrap(),"remaining_fraction":(&pv/&total).to_string(),"prior_nodes":27616,"prior_safe":22808,"prior_splits":4808,"prior_pending":24,"new_safe":sc-22808,"new_splits":sx-4808,"new_safe_fraction":(&sv/&total-q(16381,16384)).to_string(),"new_root_tested":root_tested,"new_root_safe":root_safe,"root_tested":18024+root_tested,"root_safe":13700+root_safe,"root_tested_fraction":(q(1,1)+&root_test_vol/&total).to_string(),"root_safe_fraction":(q(25519,32768)+&root_safe_vol/&total).to_string(),"zero_replay_count":18024+root_tested,"full_recurrent_replay_count":9592+tested-root_tested,"pending_roots":0usize-root_tested,"pending_children":pc-(0usize-root_tested),"resume_checkpoint_sha256":hash(&old_raw),"max_refinement_depth":depth,"first_unresolved_reverse_slab_counts":fail,"split_axes_xyvxvy":axes,"final_gate_slab_visits":visits,"full_scan_slab_count":tested*20,"cache_t9_count":sc,"cache_manifest":manifest,"prior_cache_load_s":load8,"prior_cache_files":files8,"prior_cache_bytes":bytes8,"cache7_load_s":load7,"cache6_load_s":load_s,"search_s":search,"elapsed_s":start.elapsed().as_secs_f64(),"threads":threads,"waves":waves,"stop_reason":reason,"forest_audit":"PASS","checkpoint_sha256":hash(&raw8),"cache_index_sha256":"6ea15352f50ccbc34491fc1ed2b252322dbfb02f9d5ee8e6b35d90d759a6d955","pilot_sha256":hash(&pilot_raw),"model_sha256":ONNX});
    save("layer-9s.json",&json!({"summary":summary,"initial_boxes":base.iter().map(enc).collect::<Vec<_>>(),"prior_keys":prior_keys,"records":rec.iter().map(|r|json!({"root":r.n.root,"path":r.n.path,"box":enc(&r.n.b),"kind":r.kind,"axis":r.axis,"mask":r.mask,"score":r.score})).collect::<Vec<_>>() }))?;
    save("summary.json",&summary)?;let mut compact=summary;compact.as_object_mut().unwrap().remove("cache_manifest");println!("{}",serde_json::to_string_pretty(&compact).unwrap());Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("REJECT: {e}");std::process::exit(1)}}
