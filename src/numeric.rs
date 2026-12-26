use super::{R,Q,q,Box4};
use num_traits::ToPrimitive;
#[derive(Clone,Copy,Debug)]struct I{l:f64,h:f64}
impl I{
    fn p(x:f64)->Self{Self{l:x,h:x}}
    fn new(l:f64,h:f64)->Self{assert!(l.is_finite()&&h.is_finite()&&l<=h);Self{l,h}}
    fn add(self,b:Self)->Self{if self.l==0.&&self.h==0.{return b}if b.l==0.&&b.h==0.{return self}Self::new((self.l+b.l).next_down(),(self.h+b.h).next_up())}
    fn neg(self)->Self{Self::new(-self.h,-self.l)}
    fn sub(self,b:Self)->Self{self.add(b.neg())}
    fn mul(self,b:Self)->Self{if (self.l==0.&&self.h==0.)||(b.l==0.&&b.h==0.){return Self::p(0.)}let x=[self.l*b.l,self.l*b.h,self.h*b.l,self.h*b.h];Self::new(x.iter().copied().fold(f64::INFINITY,f64::min).next_down(),x.iter().copied().fold(f64::NEG_INFINITY,f64::max).next_up())}
    fn div(self,b:Self)->Self{assert!(b.l>0.);self.mul(Self::new((1./b.h).next_down(),(1./b.l).next_up()))}
    fn maxabs(self)->f64{self.l.abs().max(self.h.abs())}
}
fn rat(x:&Q)->I{
    let mut l=x.to_f64().unwrap();let mut h=l;
    while Q::from_float(l).unwrap()>*x{l=l.next_down()}
    while Q::from_float(h).unwrap()<*x{h=h.next_up()}
    I::new(l,h)
}
fn tanh_point(x:f64)->I{
    if x<0.{return tanh_point(-x).neg()}
    if x==0.{return I::p(0.)}
    if x>=32.{return I::new(1f64.next_down(),1.)}
    let y=I::p(x).mul(I::p(1./32.));
    let mut term=I::p(1.);let mut e=term;
    for k in 1..=20{term=term.mul(y).div(I::p(k as f64));e=e.add(term)}
    e=e.add(I::new(0.,4e-20));
    for _ in 0..6{e=e.mul(e)}
    let v=e.sub(I::p(1.)).div(e.add(I::p(1.)));
    I::new(v.l.max(0.),v.h.min(1.))
}
fn tanh(x:I)->I{I::new(tanh_point(x.l).l,tanh_point(x.h).h)}
#[derive(Clone,Copy)]enum F<'a>{N(u64),B(&'a[u8])}
fn var(b:&[u8],p:&mut usize)->R<u64>{
    let mut x=0u64;for j in 0..10{let c=*b.get(*p).ok_or("truncated varint")?;*p+=1;if j==9&&c>1{return Err("overflow".into())}x|=((c&127)as u64)<<(7*j);if c<128{return Ok(x)}}Err("varint".into())
}
fn fields(b:&[u8])->R<Vec<(u64,F<'_>)>>{
    let mut p=0;let mut v=Vec::new();
    while p<b.len(){let k=var(b,&mut p)?;let f=k>>3;if f==0{return Err("field 0".into())}
        let x=match k&7{0=>F::N(var(b,&mut p)?),2=>{let n=usize::try_from(var(b,&mut p)?).map_err(|_|"length")?;let e=p.checked_add(n).ok_or("length")?;let z=b.get(p..e).ok_or("truncation")?;p=e;F::B(z)},1|5=>{let n=if k&7==1{8}else{4};let e=p.checked_add(n).ok_or("length")?;let z=b.get(p..e).ok_or("truncation")?;p=e;F::B(z)},_=>return Err("wire type".into())};v.push((f,x))
    }Ok(v)
}
fn bs<'a>(v:&[(u64,F<'a>)],k:u64)->Vec<&'a[u8]>{v.iter().filter_map(|(n,f)|if *n==k{if let F::B(b)=f{Some(*b)}else{None}}else{None}).collect()}
fn ns(v:&[(u64,F<'_>)],k:u64)->Vec<u64>{v.iter().filter_map(|(n,f)|if *n==k{if let F::N(b)=f{Some(*b)}else{None}}else{None}).collect()}
fn one<'a>(v:&[(u64,F<'a>)],k:u64)->R<&'a[u8]>{let a=bs(v,k);if a.len()!=1{return Err("expected field".into())}Ok(a[0])}
fn txt(b:&[u8])->R<String>{String::from_utf8(b.to_vec()).map_err(|_|"utf8".into())}
pub(super) struct Tensor{dims:Vec<usize>,data:Vec<f64>}
pub(super) enum Op{Mul(Tensor),Add(Tensor),Tanh}
pub(super) fn model(b:&[u8])->R<(Vec<Op>,usize)>{
    let m=fields(b)?;let g=fields(one(&m,7)?)?;
    let input=bs(&g,11);let output=bs(&g,12);
    if input.len()!=1||output.len()!=1{return Err("I/O count".into())}
    let mut prev=txt(one(&fields(input[0])?,1)?)?;
    let end=txt(one(&fields(output[0])?,1)?)?;
    let mut ts=std::collections::BTreeMap::new();let mut offset=None;
    for t in bs(&g,5){
        let f=fields(t)?;let name=txt(one(&f,8)?)?;
        if ns(&f,2)!=[1]||!bs(&f,13).is_empty(){return Err("tensor dtype".into())}
        let dims:Vec<usize>=ns(&f,1).into_iter().map(|x|x as usize).collect();
        let raw=one(&f,9)?;
        if raw.len()!=4*dims.iter().product::<usize>(){return Err("tensor size".into())}
        if offset.is_none(){offset=Some(raw.as_ptr() as usize-b.as_ptr() as usize)}
        let data:Vec<f64>=raw.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap()) as f64).collect();
        if data.iter().any(|x|!x.is_finite())||ts.insert(name,Tensor{dims,data}).is_some(){return Err("tensor invalid".into())}
    }
    let mut ops=Vec::new();let mut names=Vec::new();
    for n in bs(&g,1){
        let f=fields(n)?;let op=txt(one(&f,4)?)?;let ins=bs(&f,1);
        if ins.is_empty()||txt(ins[0])?!=prev||!bs(&f,5).is_empty(){return Err("node graph".into())}
        prev=txt(one(&f,2)?)?;names.push(op.clone());
        let o=match op.as_str(){
            "Tanh" if ins.len()==1=>Op::Tanh,
            "MatMul"|"Add" if ins.len()==2=>{let t=ts.remove(&txt(ins[1])?).ok_or("initializer")?;if op=="MatMul"{Op::Mul(t)}else{Op::Add(t)}},
            _=>return Err("operator".into())
        };ops.push(o);
    }
    if prev!=end||!ts.is_empty()||names!=["MatMul","MatMul","Add","Tanh","MatMul","Add","Tanh","MatMul","Add","MatMul","Tanh"]{return Err("graph mismatch".into())}
    Ok((ops,offset.ok_or("no initializer")?))
}
fn nn(ops:&[Op],mut x:Vec<I>)->Vec<I>{
    for op in ops{
        match op{
            Op::Mul(t)=>{assert_eq!(t.dims.len(),2);assert_eq!(t.dims[0],x.len());let d=t.dims[1];x=(0..d).map(|j|x.iter().enumerate().fold(I::p(0.),|a,(i,v)|a.add(v.mul(I::p(t.data[i*d+j]))))).collect()},
            Op::Add(t)=>{assert_eq!(t.dims,vec![x.len()]);for(v,b)in x.iter_mut().zip(&t.data){*v=v.add(I::p(*b))}},
            Op::Tanh=>{for v in &mut x{*v=tanh(*v)}}
        }
    }assert_eq!(x.len(),2);x
}
pub(super) struct Mat([[I;6];6]);
fn mm(a:&[[I;6];6],b:&[[I;6];6])->[[I;6];6]{std::array::from_fn(|i|std::array::from_fn(|j|(0..6).fold(I::p(0.),|s,k|s.add(a[i][k].mul(b[k][j])))))}
pub(super) fn slabs()->Vec<Mat>{flow_intervals((0..20).map(|j|I::new(rat(&q(j,20)).l,rat(&q(j+1,20)).h)).collect())}
fn flow_intervals(times:Vec<I>)->Vec<Mat>{
    let n=q(1027,1_000_000);
    let mut m=[[I::p(0.);6];6];m[0][2]=I::p(1.);m[1][3]=I::p(1.);
    m[2][0]=rat(&(q(3,1)*&n*&n));m[2][3]=rat(&(q(2,1)*&n));m[3][2]=m[2][3].neg();m[2][4]=rat(&q(1,12));m[3][5]=rat(&q(1,12));
    assert!(q(3,1)*&n*&n+q(2,1)*&n+q(1,12)<q(1,1));
    assert!(q(2,1)*&n+q(1,12)<q(1,1));
    let id:[[I;6];6]=std::array::from_fn(|i|std::array::from_fn(|j|I::p(if i==j{1.}else{0.})));
    let mut coeff=vec![id];for k in 1..=18{let mut a=mm(coeff.last().unwrap(),&m);for r in &mut a{for v in r{*v=v.div(I::p(k as f64))}}coeff.push(a)}
    times.into_iter().map(|t|{
        let mut s=id;let mut power=I::p(1.);
        for a in &coeff[1..]{power=power.mul(t);for i in 0..6{for k in 0..6{s[i][k]=s[i][k].add(a[i][k].mul(power))}}}
        for r in &mut s{for v in r{*v=v.add(I::new(-2e-17,2e-17))}}Mat(s)
    }).collect()
}
fn state(m:&Mat,x:&[I])->[I;4]{std::array::from_fn(|i|(0..6).fold(I::p(0.),|s,j|s.add(m.0[i][j].mul(x[j]))))}
fn safe(z:[I;4])->bool{
    let w=rat(&q(7071067811865475,10_000_000_000_000_000));
    let r=w.mul(z[0].add(z[1]));
    let lim=rat(&q(1,5)).add(rat(&q(2054,1_000_000)).mul(r));
    let v=I::p(z[2].maxabs()).mul(I::p(z[2].maxabs())).add(I::p(z[3].maxabs()).mul(I::p(z[3].maxabs())));
    lim.l>0.&&I::p(lim.l).mul(I::p(lim.l)).l>=v.h
}
pub(super) fn verify(ops:&[Op],mats:&[Mat],b:&Box4)->Vec<bool>{
    let x:Vec<I>=(0..4).map(|k|I::new(rat(&b.l[k]).l,rat(&b.h[k]).h)).collect();
    let mut univ=x.clone();univ.extend([I::new(-1.,1.);2]);
    let mut all:Vec<bool>=mats.iter().map(|m|safe(state(m,&univ))).collect();
    if all.iter().any(|v|!*v){let u=nn(ops,x.clone());let mut zu=x;zu.extend(u);
        for(j,m)in mats.iter().enumerate(){if !all[j]{all[j]=safe(state(m,&zu))}}
    }all
}


// Forward affine enclosure: coefficient intervals for c, four shared normalized inputs,
// and one interval residual. The input symbol vector is common to every coordinate.
#[derive(Clone,Copy)]
struct Aff([I;6]);
impl Aff {
    fn constant(x:I)->Self{let mut a=[I::p(0.);6];a[0]=x;Self(a)}
    fn add(self,b:Self)->Self{Self(std::array::from_fn(|i|self.0[i].add(b.0[i])))}
    fn scale(self,s:I)->Self{Self(std::array::from_fn(|i|self.0[i].mul(s)))}
    fn range(self)->I{
        let mut z=self.0[0];
        for k in 1..5{let a=self.0[k].maxabs();z=z.add(I::new(-a,a))}
        z.add(self.0[5])
    }
    fn at(self,mask:usize)->I{
        let mut z=self.0[0];
        for k in 0..4{z=z.add(if mask&(1<<k)!=0{self.0[k+1]}else{self.0[k+1].neg()})}
        z.add(self.0[5])
    }
}
fn intersect(a:I,b:I)->I{I::new(a.l.max(b.l),a.h.min(b.h))}
fn minabs(x:I)->f64{if x.l>0.{x.l}else if x.h<0.{-x.h}else{0.}}
fn affine_tanh(x:Aff,known:I)->(Aff,I){
    let p=intersect(x.range(),known);
    let fl=tanh_point(p.l);let fu=tanh_point(p.h);
    let f=I::new(fl.l,fu.h);
    let max=f.maxabs();let min=minabs(f);
    let der=(I::p(1.).sub(I::p(min).mul(I::p(min))).h).min(1.).max(0.);
    let curv=I::p(2.).mul(I::p(max)).mul(I::p(der)).h;
    let width=I::p(p.h).sub(I::p(p.l)).h;
    let err=I::p(curv).mul(I::p(width)).mul(I::p(width)).mul(I::p(0.125)).h;
    let slope=if p.h>p.l{((fu.h-fl.l)/(p.h-p.l)).clamp(0.,1.)}else{0.};
    assert!(slope.is_finite());
    let s=I::p(slope);
    let rl=fl.sub(s.mul(I::p(p.l)));
    let ru=fu.sub(s.mul(I::p(p.h)));
    // Residual f(x)-s*x differs from its chord by <= M width^2/8.
    // Convex (negative input): residual lies below chord; concave: above.
    let res=I::new(rl.l.min(ru.l),rl.h.max(ru.h))
       .add(I::new(if p.l>=0.{0.}else{-err},if p.h<=0.{0.}else{err}));
    let mut a=x.scale(s);a.0[5]=a.0[5].add(res);
    let r=a.range();
    if r.h-r.l>4f64.min(2.*(f.h-f.l)){a=Aff::constant(f)}
    (a,f)
}
fn nn_aff(ops:&[Op],mut a:Vec<Aff>,mut x:Vec<I>)->(Vec<Aff>,Vec<I>){
    for op in ops{
        match op{
            Op::Mul(t)=>{
                assert_eq!(t.dims.len(),2);assert_eq!(t.dims[0],a.len());let d=t.dims[1];
                let na=(0..d).map(|j|a.iter().enumerate().fold(Aff::constant(I::p(0.)),|s,(i,v)|s.add(v.scale(I::p(t.data[i*d+j]))))).collect();
                let nx=(0..d).map(|j|x.iter().enumerate().fold(I::p(0.),|s,(i,v)|s.add(v.mul(I::p(t.data[i*d+j]))))).collect();
                a=na;x=nx;
            }
            Op::Add(t)=>{assert_eq!(t.dims,vec![a.len()]);for ((v,k),b) in a.iter_mut().zip(x.iter_mut()).zip(&t.data){v.0[0]=v.0[0].add(I::p(*b));*k=k.add(I::p(*b));}}
            Op::Tanh=>{for(v,k)in a.iter_mut().zip(x.iter_mut()){let (z,w)=affine_tanh(*v,*k);*v=z;*k=w;}}
        }
    }
    assert_eq!(a.len(),2);(a,x)
}
fn aff_state(m:&Mat,x:&[Aff])->[Aff;4]{std::array::from_fn(|i|(0..6).fold(Aff::constant(I::p(0.)),|s,j|s.add(x[j].scale(m.0[i][j]))))}
fn safe_norm(z:[I;4])->bool{
    // Lower radial squared bound, upper velocity squared bound, then avoid sqrt:
    // if v^2 <= c^2 + b^2 r^2 + 2cb sqrt(r^2), certify using an
    // exact rational lower approximation to sqrt, checked by interval square.
    let r=I::p(minabs(z[0])).mul(I::p(minabs(z[0]))).add(I::p(minabs(z[1])).mul(I::p(minabs(z[1]))));
    let mut rl=r.l.max(0.).sqrt();
    for _ in 0..8{if rl<=0.||I::p(rl).mul(I::p(rl)).h<=r.l.max(0.){break}rl=rl.next_down()} if rl>0.&&I::p(rl).mul(I::p(rl)).h>r.l.max(0.){rl=0.}
    let lim=rat(&q(1,5)).add(rat(&q(2054,1_000_000)).mul(I::p(rl)));
    let v=I::p(z[2].maxabs()).mul(I::p(z[2].maxabs())).add(I::p(z[3].maxabs()).mul(I::p(z[3].maxabs())));
    lim.l>0.&&I::p(lim.l).mul(I::p(lim.l)).l>=v.h
}
fn any_safe(z:[I;4])->bool{safe_norm(z)||safe(z)}
// For fixed admissible affine coefficients and residual, the support-margin
// is concave in shared normalized inputs. Each vertex checked with all
// coefficient/residual choices enclosed; hence all points are safe.
fn vertex(a:[Aff;4])->bool{(0..16).all(|k|safe(std::array::from_fn(|j|a[j].at(k))))}
pub(super) fn engine_verify(ops:&[Op],mats:&[Mat],b:&Box4)->Vec<[bool;5]>{
    let x:Vec<I>=(0..4).map(|k|I::new(rat(&b.l[k]).l,rat(&b.h[k]).h)).collect();
    let mut univ=x.clone();univ.extend([I::new(-1.,1.);2]);
    let cheap:Vec<bool>=mats.iter().map(|m|any_safe(state(m,&univ))).collect();
    if cheap.iter().all(|v|*v){return cheap.iter().map(|v|[*v,false,false,false,false]).collect()}
    let a:Vec<Aff>=(0..4).map(|k|{
        let mut f=Aff::constant(rat(&((&b.l[k]+&b.h[k])/q(2,1))));
        f.0[k+1]=rat(&((&b.h[k]-&b.l[k])/q(2,1)));f
    }).collect();
    let (u,independent)=nn_aff(ops,a.clone(),x.clone());
    let mut ib=x.clone();ib.extend(nn(ops,x.clone()));
    let mut collapsed=x;collapsed.extend(u.iter().zip(independent).map(|(v,w)|intersect(v.range(),w)));
    let mut rel=a;rel.extend(u);
    mats.iter().zip(cheap).map(|(m,c)|{
        if c{return [true,false,false,false,false]}
        let i=any_safe(state(m,&ib));
        let j=any_safe(state(m,&collapsed));
        let z=aff_state(m,&rel);
        let k=any_safe(z.map(Aff::range));
        let v=if i||j||k{false}else{vertex(z)};
        [false,i,j,k,v]
    }).collect()
}


// B1 forward affine carry. N is number of shared symbols; residual is per coordinate.
#[derive(Clone,Copy)]
struct Carry<const N:usize>{c:I,g:[I;N],r:I}
impl<const N:usize> Carry<N>{
    fn constant(c:I)->Self{Self{c,g:[I::p(0.);N],r:I::p(0.)}}
    fn add(self,b:Self)->Self{Self{c:self.c.add(b.c),g:std::array::from_fn(|i|self.g[i].add(b.g[i])),r:self.r.add(b.r)}}
    fn scale(self,s:I)->Self{Self{c:self.c.mul(s),g:self.g.map(|v|v.mul(s)),r:self.r.mul(s)}}
    fn at(self,mask:Option<usize>)->I{
        let mut z=self.c;
        for (k,g) in self.g.iter().enumerate(){
            let t=if let Some(m)=mask.filter(|_|k<4){if m&(1<<k)!=0{*g}else{g.neg()}}
                else{let a=g.maxabs();I::new(-a,a)};
            z=z.add(t)
        }
        z.add(self.r)
    }
    fn range(self)->I{self.at(None)}
}
#[derive(Clone,Copy)]
pub(super) struct Reach<const N:usize>{a:[Carry<N>;4],x:[I;4]}
fn midpoint(x:I)->f64{(x.l*0.5+x.h*0.5).clamp(x.l,x.h)}
fn radius(x:I,c:f64)->f64{I::p(c).sub(I::p(x.l)).h.max(I::p(x.h).sub(I::p(c)).h).max(0.)}
pub(super) fn init_reach<const N:usize>(b:&Box4)->Reach<N>{
    assert!(N>=4);
    let x=std::array::from_fn(|k|I::new(rat(&b.l[k]).l,rat(&b.h[k]).h));
    let a=std::array::from_fn(|k|{
        let mut f=Carry::constant(rat(&((&b.l[k]+&b.h[k])/q(2,1))));
        f.g[k]=rat(&((&b.h[k]-&b.l[k])/q(2,1)));f
    });Reach{a,x}
}
fn reset<const N:usize>(x:[I;4])->Reach<N>{
    let a=std::array::from_fn(|k|{let c=midpoint(x[k]);let mut a=Carry::constant(I::p(c));a.g[k]=I::p(radius(x[k],c));a});
    Reach{a,x}
}
fn carry_tanh<const N:usize>(x:Carry<N>,known:I)->(Carry<N>,I){
    let p=intersect(x.range(),known);
    let fl=tanh_point(p.l);let fu=tanh_point(p.h);let f=I::new(fl.l,fu.h);
    let mx=f.maxabs();let mn=minabs(f);
    let der=I::p(1.).sub(I::p(mn).mul(I::p(mn))).h.min(1.).max(0.);
    let curv=I::p(2.).mul(I::p(mx)).mul(I::p(der)).h;
    let width=I::p(p.h).sub(I::p(p.l)).h;
    let err=I::p(curv).mul(I::p(width)).mul(I::p(width)).mul(I::p(0.125)).h;
    let slope=if p.h>p.l{((fu.h-fl.l)/(p.h-p.l)).clamp(0.,1.)}else{0.};
    assert!(slope.is_finite());
    let s=I::p(slope);
    let rl=fl.sub(s.mul(I::p(p.l)));let ru=fu.sub(s.mul(I::p(p.h)));
    let res=I::new(rl.l.min(ru.l),rl.h.max(ru.h)).add(I::new(if p.l>=0.{0.}else{-err},if p.h<=0.{0.}else{err}));
    let mut a=x.scale(s);a.r=a.r.add(res);
    let r=a.range();
    if r.h-r.l>4f64.min(2.*(f.h-f.l)){a=Carry::constant(f)}
    (a,f)
}
fn carry_nn<const N:usize>(ops:&[Op],mut a:Vec<Carry<N>>,mut x:Vec<I>)->(Vec<Carry<N>>,Vec<I>){
    for op in ops{
        match op{
            Op::Mul(t)=>{
                assert_eq!(t.dims.len(),2);assert_eq!(t.dims[0],a.len());let d=t.dims[1];
                let na=(0..d).map(|j|a.iter().enumerate().fold(Carry::constant(I::p(0.)),|s,(i,v)|s.add(v.scale(I::p(t.data[i*d+j]))))).collect();
                let nx=(0..d).map(|j|x.iter().enumerate().fold(I::p(0.),|s,(i,v)|s.add(v.mul(I::p(t.data[i*d+j]))))).collect();
                a=na;x=nx;
            }
            Op::Add(t)=>{assert_eq!(t.dims,vec![a.len()]);for ((v,k),b) in a.iter_mut().zip(x.iter_mut()).zip(&t.data){v.c=v.c.add(I::p(*b));*k=k.add(I::p(*b));}}
            Op::Tanh=>{for(v,k)in a.iter_mut().zip(x.iter_mut()){let(z,w)=carry_tanh(*v,*k);*v=z;*k=w;}}
        }
    }
    assert_eq!(a.len(),2);(a,x)
}
fn carry_state<const N:usize>(m:&Mat,x:&[Carry<N>])->[Carry<N>;4]{
    std::array::from_fn(|i|(0..6).fold(Carry::constant(I::p(0.)),|s,j|s.add(x[j].scale(m.0[i][j]))))
}
fn carry_vertex<const N:usize>(a:[Carry<N>;4])->bool{(0..16).all(|k|safe(std::array::from_fn(|j|a[j].at(Some(k)))))}
pub(super) fn endpoint()->Mat{flow_intervals(vec![I::p(1.)]).pop().unwrap()}
fn width(x:I)->f64{I::p(x.h).sub(I::p(x.l)).h}
pub(super) fn hull<const N:usize>(states:&[Reach<N>])->Reach<N>{
    assert!(!states.is_empty());
    let x=std::array::from_fn(|k|I::new(states.iter().map(|s|s.x[k].l).fold(f64::INFINITY,f64::min),states.iter().map(|s|s.x[k].h).fold(f64::NEG_INFINITY,f64::max)));
    reset(x)
}
pub(super) fn state_json<const N:usize>(s:&Reach<N>)->serde_json::Value{
    serde_json::json!({"box":s.x.map(|x|[x.l,x.h]),"width":s.x.map(width),"residual_width":s.a.map(|a|width(a.r)),"affine":s.a.iter().map(|a|serde_json::json!({"center":[a.c.l,a.c.h],"generators":a.g.iter().map(|v|[v.l,v.h]).collect::<Vec<_>>(),"residual":[a.r.l,a.r.h]})).collect::<Vec<_>>()})
}
pub(super) fn step<const N:usize>(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<N>,k:usize,box_reset:bool)->(Reach<N>,serde_json::Value){
    let (u,ind)=carry_nn(ops,s.a.to_vec(),s.x.to_vec());
    let mut univ=s.x.to_vec();univ.extend([I::new(-1.,1.);2]);
    let mut ib=s.x.to_vec();ib.extend(nn(ops,s.x.to_vec()));
    let mut collapsed=s.x.to_vec();collapsed.extend(u.iter().zip(ind).map(|(v,w)|intersect(v.range(),w)));
    let mut rel=s.a.to_vec();rel.extend(u);
    let mut masks=Vec::new();
    for m in mats{
        let c=any_safe(state(m,&univ));
        let i=if c{false}else{any_safe(state(m,&ib))};
        let j=if c||i{false}else{any_safe(state(m,&collapsed))};
        let z=carry_state(m,&rel);
        let cb=state(m,&collapsed);let zz=std::array::from_fn(|p|intersect(z[p].range(),cb[p]));
        let a=if c||i||j{false}else{any_safe(zz)};
        let v=if c||i||j||a{false}else{carry_vertex(z)};
        masks.push([c,i,j,a,v]);
    }
    let mut a=carry_state(end,&rel);
    let bx=state(end,&collapsed);
    let x=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    let before=a.map(|v|width(v.r));
    if N>4&&!box_reset{
        assert_eq!((N-4)%4,0);
        let slot=4+4*(k%((N-4)/4));
        for j in 0..4{
            for t in slot..slot+4{
                let v=a[j].g[t].maxabs();
                a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);
            }
            let c=midpoint(a[j].r);let r=radius(a[j].r,c);
            a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
        }
    }
    let out=if box_reset{reset(x)}else{Reach{a,x}};
    let n=masks.iter().filter(|m|m.iter().any(|x|*x)).count();
    let row=serde_json::json!({"step":k+1,"safe_slabs":n,"all_safe":n==20,"masks":masks,"endpoint":state_json(&out),"residual_width_before_recenter":before});
    (out,row)
}


pub(super) fn advance_only<const N:usize>(ops:&[Op],end:&Mat,s:Reach<N>,k:usize)->Reach<N>{
    let (u,ind)=carry_nn(ops,s.a.to_vec(),s.x.to_vec());
    let mut collapsed=s.x.to_vec();collapsed.extend(u.iter().zip(ind).map(|(v,w)|intersect(v.range(),w)));
    let mut rel=s.a.to_vec();rel.extend(u);
    let mut a=carry_state(end,&rel);
    let bx=state(end,&collapsed);
    let x=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    if N>4{
        assert_eq!((N-4)%4,0);
        let slot=4+4*(k%((N-4)/4));
        for j in 0..4{
            for t in slot..slot+4{
                let v=a[j].g[t].maxabs();
                a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);
            }
            let c=midpoint(a[j].r);let r=radius(a[j].r,c);
            a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
        }
    }
    Reach{a,x}
}
pub(super) fn second_masks(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->(Vec<bool>,Vec<bool>){
    let s=advance_only(ops,end,init_reach::<24>(b),0);
    let (_,r)=step(ops,mats,end,s,1,false);
    let read=|v:&serde_json::Value|v["masks"].as_array().unwrap().iter().map(|a|a.as_array().unwrap().iter().any(|x|x.as_bool().unwrap())).collect::<Vec<bool>>();
    let a=read(&r);
    if a.iter().all(|x|*x){return(a,vec![false;20])}
    let (_,r)=step(ops,mats,end,reset::<4>(s.x),1,true);
    (a,read(&r))
}


pub(super) fn target_masks(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4,k:usize)->(Vec<bool>,Vec<bool>){
    assert!((2..5).contains(&k));
    let mut s=init_reach::<24>(b);
    for j in 0..k{s=advance_only(ops,end,s,j)}
    let (_,r)=step(ops,mats,end,s,k,false);
    let read=|v:&serde_json::Value|v["masks"].as_array().unwrap().iter().map(|a|a.as_array().unwrap().iter().any(|x|x.as_bool().unwrap())).collect::<Vec<bool>>();
    let a=read(&r);
    if a.iter().all(|x|*x){return(a,vec![false;20])}
    let (_,r)=step(ops,mats,end,reset::<4>(s.x),k,true);
    (a,read(&r))
}


#[derive(Clone,Copy)]struct Line{s:f64,b:f64}
#[derive(Clone,Copy)]struct Env{lo:Line,hi:Line,f:I}
fn curvature(f:I)->f64{
    let mn=minabs(f);let d=I::p(1.).sub(I::p(mn).mul(I::p(mn))).h.min(1.).max(0.);
    I::p(2.).mul(I::p(f.maxabs())).mul(I::p(d)).h
}
fn envelope(p:I)->Env{
    let fl=tanh_point(p.l);let fu=tanh_point(p.h);let f=I::new(fl.l,fu.h);
    if p.l==p.h{return Env{lo:Line{s:0.,b:f.l},hi:Line{s:0.,b:f.h},f}}
    let c=midpoint(p);
    let mut grid=Vec::new();for j in 0..=8{
        let x=if j==0{p.l}else if j==8{p.h}else{(p.l+(p.h-p.l)*(j as f64/8.)).clamp(p.l,p.h)};
        grid.push((x,tanh_point(x)))
    }
    assert!(grid.windows(2).all(|w|w[0].0<=w[1].0));
    let der=|x:f64|{let t=tanh_point(x);let y=midpoint(t);(1.-y*y).clamp(0.,1.)};
    let slopes=[0.,((fu.h-fl.l)/(p.h-p.l)).clamp(0.,1.),der(c),der(p.l),der(p.h)];
    let mut lo=Line{s:0.,b:f.l};let mut hi=Line{s:0.,b:f.h};
    for s in slopes{
        let mut l=f64::INFINITY;let mut h=f64::NEG_INFINITY;
        for w in grid.windows(2){
            let (a,fa)=w[0];let (b,fb)=w[1];
            let ra=fa.sub(I::p(s).mul(I::p(a)));let rb=fb.sub(I::p(s).mul(I::p(b)));
            let d=I::p(b).sub(I::p(a)).h;
            let err=I::p(curvature(I::new(fa.l,fb.h))).mul(I::p(d)).mul(I::p(d)).mul(I::p(0.125)).h;
            let r=I::new(ra.l.min(rb.l),ra.h.max(rb.h)).add(I::new(if a>=0.{0.}else{-err},if b<=0.{0.}else{err}));
            l=l.min(r.l);h=h.max(r.h)
        }
        if s*c+l>lo.s*c+lo.b{lo=Line{s,b:l}}
        if s*c+h<hi.s*c+hi.b{hi=Line{s,b:h}}
    }Env{lo,hi,f}
}
fn trace<const N:usize>(ops:&[Op],s:Reach<N>)->Vec<Option<Vec<Env>>>{
    let mut a=s.a.to_vec();let mut x=s.x.to_vec();let mut out=Vec::new();
    for op in ops{
        match op{
            Op::Mul(t)=>{
                let d=t.dims[1];
                let na=(0..d).map(|j|a.iter().enumerate().fold(Carry::constant(I::p(0.)),|s,(i,v)|s.add(v.scale(I::p(t.data[i*d+j]))))).collect();
                let nx=(0..d).map(|j|x.iter().enumerate().fold(I::p(0.),|s,(i,v)|s.add(v.mul(I::p(t.data[i*d+j]))))).collect();
                a=na;x=nx;out.push(None)
            },
            Op::Add(t)=>{for((v,k),b)in a.iter_mut().zip(x.iter_mut()).zip(&t.data){v.c=v.c.add(I::p(*b));*k=k.add(I::p(*b))}out.push(None)},
            Op::Tanh=>{
                let mut e=Vec::new();for(v,k)in a.iter_mut().zip(x.iter_mut()){
                    e.push(envelope(intersect(v.range(),*k)));let(z,w)=carry_tanh(*v,*k);*v=z;*k=w;
                }out.push(Some(e))
            }
        }
    }out
}
#[derive(Clone,Copy)]struct Form{w:[I;4],b:I}
fn back(ops:&[Op],env:&[Option<Vec<Env>>],output:usize,upper:bool)->Form{
    let mut w=vec![I::p(0.);2];w[output]=I::p(1.);let mut b=I::p(0.);
    for (op,e) in ops.iter().zip(env).rev(){
        match op{
            Op::Add(t)=>{for(v,c)in w.iter().zip(&t.data){b=b.add(v.mul(I::p(*c)))}},
            Op::Mul(t)=>{let d=t.dims[1];assert_eq!(d,w.len());w=(0..t.dims[0]).map(|i|(0..d).fold(I::p(0.),|a,j|a.add(w[j].mul(I::p(t.data[i*d+j]))))).collect()},
            Op::Tanh=>{
                for(v,e)in w.iter_mut().zip(e.as_ref().unwrap()){
                    if v.l>=0.||v.h<=0.{
                        let pos=v.l>=0.;let line=if pos==upper{e.hi}else{e.lo};
                        b=b.add(v.mul(I::p(line.b)));*v=v.mul(I::p(line.s));
                    }else{b=b.add(v.mul(e.f));*v=I::p(0.)}
                }
            }
        }
    }
    Form{w:w.try_into().unwrap(),b}
}
fn eval_form<const N:usize>(f:Form,s:Reach<N>)->I{
    let mut a=Carry::constant(f.b);let mut x=f.b;
    for j in 0..4{a=a.add(s.a[j].scale(f.w[j]));x=x.add(s.x[j].mul(f.w[j]))}
    intersect(a.range(),x)
}
fn compose<const N:usize>(m:&Mat,j:usize,forms:&[[Form;2];2],u:[I;2],s:Reach<N>,upper:bool)->f64{
    let mut f=Form{w:std::array::from_fn(|i|m.0[j][i]),b:I::p(0.)};
    for i in 0..2{
        let g=m.0[j][4+i];
        if g.l>=0.||g.h<=0.{
            let p=forms[i][usize::from((g.l>=0.)==upper)];
            for k in 0..4{f.w[k]=f.w[k].add(g.mul(p.w[k]))}f.b=f.b.add(g.mul(p.b));
        }else{f.b=f.b.add(g.mul(u[i]))}
    }
    let v=eval_form(f,s);if upper{v.h}else{v.l}
}
fn root_bound(v:f64,upper:bool)->f64{
    let v=v.max(0.);let mut r=v.sqrt();
    for _ in 0..8{
        let z=I::p(r).mul(I::p(r));
        if (upper&&z.l>=v)||(!upper&&z.h<=v){return r}
        if r==0.&&!upper{return 0.}
        r=if upper{r.next_up()}else{r.next_down()};
    }
    if upper{v.max(1.).next_up()}else{0.}
}
fn margin(z:[I;4],support_only:bool)->f64{
    let w=rat(&q(7071067811865475,10_000_000_000_000_000));
    let support=w.mul(z[0].add(z[1])).l;
    let rs=I::p(minabs(z[0])).mul(I::p(minabs(z[0]))).add(I::p(minabs(z[1])).mul(I::p(minabs(z[1]))));
    let r=if support_only{support}else{support.max(root_bound(rs.l,false))};
    let v=I::p(z[2].maxabs()).mul(I::p(z[2].maxabs())).add(I::p(z[3].maxabs()).mul(I::p(z[3].maxabs())));
    rat(&q(1,5)).add(rat(&q(2054,1_000_000)).mul(I::p(r))).sub(I::p(root_bound(v.h,true))).l
}
fn forward_margin<const N:usize>(ops:&[Op],mats:&[Mat],s:Reach<N>)->Vec<f64>{
    let (u,ind)=carry_nn(ops,s.a.to_vec(),s.x.to_vec());
    let mut univ=s.x.to_vec();univ.extend([I::new(-1.,1.);2]);
    let mut ib=s.x.to_vec();ib.extend(nn(ops,s.x.to_vec()));
    let mut coll=s.x.to_vec();coll.extend(u.iter().zip(ind).map(|(v,w)|intersect(v.range(),w)));
    let mut rel=s.a.to_vec();rel.extend(u);
    mats.iter().map(|m|{
        let z=carry_state(m,&rel);let cb=state(m,&coll);
        let zz=std::array::from_fn(|j|intersect(z[j].range(),cb[j]));
        let vertex=(0..16).map(|k|margin(std::array::from_fn(|j|z[j].at(Some(k))),true)).fold(f64::INFINITY,f64::min);
        margin(state(m,&univ),false).max(margin(state(m,&ib),false)).max(margin(cb,false)).max(margin(zz,false)).max(vertex)
    }).collect()
}
pub(super) fn pilot(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->serde_json::Value{
    let t=std::time::Instant::now();let mut s=init_reach::<24>(b);
    for k in 0..2{s=advance_only(ops,end,s,k)}
    let replay=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();
    let a=forward_margin(ops,mats,s);let r=forward_margin(ops,mats,reset::<4>(s.x));
    let base:Vec<_>=a.iter().zip(r).map(|(x,y)|x.max(y)).collect();
    let forward_s=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();
    let env=trace(ops,s);let f:[[Form;2];2]=std::array::from_fn(|j|[back(ops,&env,j,false),back(ops,&env,j,true)]);
    let plain=nn(ops,s.x.to_vec());
    let u=std::array::from_fn(|i|intersect(plain[i],I::new(eval_form(f[i][0],s).l,eval_form(f[i][1],s).h)));
    let back:Vec<_>=mats.iter().map(|m|{
        let z:[I;4]=std::array::from_fn(|j|I::new(compose(m,j,&f,u,s,false),compose(m,j,&f,u,s,true)));
        let mut col=s.x.to_vec();col.extend(u);
        let x=state(m,&col);
        margin(std::array::from_fn(|j|intersect(z[j],x[j])),false)
    }).collect();
    let hybrid:Vec<_>=base.iter().zip(&back).map(|(a,b)|a.max(*b)).collect();
    serde_json::json!({"baseline":base,"backward":back,"hybrid":hybrid,"replay_s":replay,"forward_s":forward_s,"backward_s":t.elapsed().as_secs_f64(),"force_ibp":plain.iter().map(|v|[v.l,v.h]).collect::<Vec<_>>(),"force_backward":u.map(|v|[v.l,v.h])})
}


struct Prepared<const N:usize>{univ:Vec<I>,ib:Vec<I>,coll:Vec<I>,rel:Vec<Carry<N>>}
fn prepare<const N:usize>(ops:&[Op],s:Reach<N>)->Prepared<N>{
    let (u,ind)=carry_nn(ops,s.a.to_vec(),s.x.to_vec());
    let mut univ=s.x.to_vec();univ.extend([I::new(-1.,1.);2]);
    let mut ib=s.x.to_vec();ib.extend(nn(ops,s.x.to_vec()));
    let mut coll=s.x.to_vec();coll.extend(u.iter().zip(ind).map(|(v,w)|intersect(v.range(),w)));
    let mut rel=s.a.to_vec();rel.extend(u);
    Prepared{univ,ib,coll,rel}
}
fn fast_forward<const N:usize>(p:&Prepared<N>,m:&Mat)->bool{
    if any_safe(state(m,&p.univ))||any_safe(state(m,&p.ib))||any_safe(state(m,&p.coll)){return true}
    let z=carry_state(m,&p.rel);let cb=state(m,&p.coll);
    let zz=std::array::from_fn(|j|intersect(z[j].range(),cb[j]));
    any_safe(zz)||carry_vertex(z)
}
struct BPrepared{f:[[Form;2];2],u:[I;2]}
fn prepare_back<const N:usize>(ops:&[Op],s:Reach<N>)->BPrepared{
    let env=trace(ops,s);
    let f:[[Form;2];2]=std::array::from_fn(|j|[back(ops,&env,j,false),back(ops,&env,j,true)]);
    let plain=nn(ops,s.x.to_vec());
    let u=std::array::from_fn(|i|intersect(plain[i],I::new(eval_form(f[i][0],s).l,eval_form(f[i][1],s).h)));
    BPrepared{f,u}
}
fn back_pass<const N:usize>(p:&BPrepared,s:Reach<N>,m:&Mat)->bool{
    let z:[I;4]=std::array::from_fn(|j|I::new(compose(m,j,&p.f,p.u,s,false),compose(m,j,&p.f,p.u,s,true)));
    let mut col=s.x.to_vec();col.extend(p.u);let x=state(m,&col);
    margin(std::array::from_fn(|j|intersect(z[j],x[j])),false)>=0.
}
pub(super) fn gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->(Vec<Option<u8>>,bool,bool){
    let mut s=init_reach::<24>(b);
    for k in 0..3{s=advance_only(ops,end,s,k)}
    let p=prepare(ops,s);let mut r=None;let mut backp=None;let mut mask=vec![None;20];
    for j in (0..20).rev(){
        if fast_forward(&p,&mats[j]){mask[j]=Some(1);continue}
        let resetp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(resetp,&mats[j]){mask[j]=Some(2);continue}
        let bp=backp.get_or_insert_with(||prepare_back(ops,s));
        if back_pass(bp,s,&mats[j]){mask[j]=Some(3)}else{mask[j]=Some(0);break}
    }
    (mask,r.is_some(),backp.is_some())
}


// Preserve a one-sided symbolic form instead of immediately evaluating it.
fn lift(m:&Mat,j:usize,p:&BPrepared,upper:bool)->Form{
    let mut f=Form{w:std::array::from_fn(|i|m.0[j][i]),b:I::p(0.)};
    for i in 0..2{
        let g=m.0[j][4+i];
        if g.l>=0.||g.h<=0.{
            let t=p.f[i][usize::from((g.l>=0.)==upper)];
            for k in 0..4{f.w[k]=f.w[k].add(g.mul(t.w[k]))}f.b=f.b.add(g.mul(t.b));
        }else{f.b=f.b.add(g.mul(p.u[i]))}
    }f
}
// Substitute z3 = E(1)[z2,u2] into a one-sided form on z3.
fn unroll(f:Form,end:&Mat,p:&BPrepared,upper:bool)->Form{
    let coeff:[I;6]=std::array::from_fn(|j|(0..4).fold(I::p(0.),|v,k|v.add(f.w[k].mul(end.0[k][j]))));
    let mut z=Form{w:std::array::from_fn(|j|coeff[j]),b:f.b};
    for i in 0..2{
        let g=coeff[4+i];
        if g.l>=0.||g.h<=0.{
            let t=p.f[i][usize::from((g.l>=0.)==upper)];
            for k in 0..4{z.w[k]=z.w[k].add(g.mul(t.w[k]))}z.b=z.b.add(g.mul(t.b));
        }else{z.b=z.b.add(g.mul(p.u[i]))}
    }z
}
fn back_box<const N:usize>(p:&BPrepared,s:Reach<N>,m:&Mat)->[I;4]{
    let mut col=s.x.to_vec();col.extend(p.u);let x=state(m,&col);
    std::array::from_fn(|j|intersect(x[j],I::new(compose(m,j,&p.f,p.u,s,false),compose(m,j,&p.f,p.u,s,true))))
}
fn forward_box<const N:usize>(p:&Prepared<N>,m:&Mat)->[I;4]{
    let z=carry_state(m,&p.rel);let cb=state(m,&p.coll);let ib=state(m,&p.ib);
    std::array::from_fn(|j|intersect(intersect(z[j].range(),cb[j]),ib[j]))
}
fn join_box(a:[I;4],b:[I;4])->[I;4]{std::array::from_fn(|j|intersect(a[j],b[j]))}
fn two_box<const N:usize>(p2:&BPrepared,p3:&BPrepared,s2:Reach<N>,m:&Mat,end:&Mat)->[I;4]{
    std::array::from_fn(|j|{
        let l=eval_form(unroll(lift(m,j,p3,false),end,p2,false),s2).l;
        let h=eval_form(unroll(lift(m,j,p3,true),end,p2,true),s2).h;
        I::new(l,h)
    })
}
fn prep_margin<const N:usize>(p:&Prepared<N>,m:&Mat)->f64{
    let z=carry_state(m,&p.rel);let cb=state(m,&p.coll);
    let zz=std::array::from_fn(|j|intersect(z[j].range(),cb[j]));
    let v=(0..16).map(|k|margin(std::array::from_fn(|j|z[j].at(Some(k))),true)).fold(f64::INFINITY,f64::min);
    margin(state(m,&p.univ),false).max(margin(state(m,&p.ib),false)).max(margin(cb,false)).max(margin(zz,false)).max(v)
}
fn widths4(x:[I;4])->[f64;4]{x.map(width)}
pub(super) fn window_pilot(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->serde_json::Value{
    let t=std::time::Instant::now();let mut s2=init_reach::<24>(b);
    for k in 0..2{s2=advance_only(ops,end,s2,k)}
    let s3=advance_only(ops,end,s2,2);
    let replay=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();
    let a=prepare(ops,s3);let ar=prepare(ops,reset::<4>(s3.x));let ab=prepare_back(ops,s3);
    let mut am=Vec::new();let mut aa=Vec::new();
    for m in mats{
        let x=join_box(forward_box(&a,m),back_box(&ab,s3,m));
        aa.push(x);
        am.push(prep_margin(&a,m).max(prep_margin(&ar,m)).max(margin(back_box(&ab,s3,m),false)));
    }
    let a4=join_box(forward_box(&a,end),back_box(&ab,s3,end));
    let baseline=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();
    let p2=prepare_back(ops,s2);
    let mut tight=s3;tight.x=join_box(s3.x,back_box(&p2,s2,end));
    let bp=prepare(ops,tight);let br=prepare(ops,reset::<4>(tight.x));let b3=prepare_back(ops,tight);
    let mut bm=Vec::new();let mut bb=Vec::new();
    for (j,m) in mats.iter().enumerate(){
        let x=join_box(aa[j],join_box(forward_box(&bp,m),back_box(&b3,tight,m)));
        bb.push(x);
        bm.push(am[j].max(prep_margin(&bp,m)).max(prep_margin(&br,m)).max(margin(x,false)));
    }
    let b4=join_box(a4,join_box(forward_box(&bp,end),back_box(&b3,tight,end)));
    let tighten=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();
    let cm:Vec<_>=mats.iter().enumerate().map(|(j,m)|bm[j].max(margin(join_box(bb[j],two_box(&p2,&b3,s2,m,end)),false))).collect();
    let c4=join_box(b4,two_box(&p2,&b3,s2,end,end));
    serde_json::json!({"one_step":am,"tight_handoff":bm,"two_step":cm,
      "z3_before_width":widths4(s3.x),"z3_after_width":widths4(tight.x),
      "z4_one_width":widths4(a4),"z4_tight_width":widths4(b4),"z4_two_width":widths4(c4),
      "z4_two_box":c4.map(|v|[v.l,v.h]),"replay_s":replay,"one_step_s":baseline,
      "tighten_extra_s":tighten,"unroll_extra_s":t.elapsed().as_secs_f64()})
}


pub(super) fn resume_gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->(Vec<Option<u8>>,bool){
    let mut s2=init_reach::<24>(b);
    for k in 0..2{s2=advance_only(ops,end,s2,k)}
    let s3=advance_only(ops,end,s2,2);
    let p=prepare(ops,s3);
    let mut r=None;let mut bp=None;
    let mut tight:Option<(Reach<24>,Prepared<24>)>=None;
    let mut tr=None;let mut tb=None;
    let mut mask=vec![None;20];
    for j in (0..20).rev(){
        let m=&mats[j];
        if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s3.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s3));
        if back_pass(backp,s3,m){mask[j]=Some(3);continue}
        let (s,t)=tight.get_or_insert_with(||{
            let p2=prepare_back(ops,s2);
            let mut s=s3;s.x=join_box(s3.x,back_box(&p2,s2,end));
            (s,prepare(ops,s))
        });
        if fast_forward(t,m){mask[j]=Some(4);continue}
        let tp=tr.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(tp,m){mask[j]=Some(5);continue}
        let q=tb.get_or_insert_with(||prepare_back(ops,*s));
        if margin(join_box(forward_box(t,m),back_box(q,*s,m)),false)>=0.{
            mask[j]=Some(6);continue
        }
        mask[j]=Some(0);break
    }
    (mask,tight.is_some())
}


pub(super) fn initial_score(b:&Box4)->f64{
    margin(init_reach::<24>(b).x,false)
}
pub(super) fn recurrent_step(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<24>,k:usize,mode:u8)->(Reach<24>,serde_json::Value){
    let p=prepare(ops,s);
    let mut r=None;let mut mask=vec![None;20];
    for j in (0..20).rev(){
        if fast_forward(&p,&mats[j]){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,&mats[j]){mask[j]=Some(2)}else{mask[j]=Some(0);break}
    }
    let mut a=carry_state(end,&p.rel);
    let bx=state(end,&p.coll);
    let ordinary=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    let do_back=mode==1||(mode==2&&(width(ordinary[2])>0.10||width(ordinary[3])>0.10));
    let x=if do_back{let bp=prepare_back(ops,s);join_box(ordinary,back_box(&bp,s,end))}else{ordinary};
    let before=a.map(|v|width(v.r));
    let slot=4+4*(k%5);
    for j in 0..4{
        for t in slot..slot+4{
            let v=a[j].g[t].maxabs();
            a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);
        }
        let c=midpoint(a[j].r);let r=radius(a[j].r,c);
        a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
    }
    let out=Reach{a,x};
    let all=mask.iter().all(|v|matches!(v,Some(1..=2)));
    let row=serde_json::json!({"mask":mask,"all_safe":all,"tightened":do_back,"ordinary_width":widths4(ordinary),"endpoint_width":widths4(x),"residual_width_before_recenter":before,"endpoint":state_json(&out)});
    (out,row)
}


#[derive(Clone,Copy)]struct Direction{v:[I;2],p:[f64;2]}
fn directions()->&'static Vec<Direction>{
    static D:std::sync::OnceLock<Vec<Direction>>=std::sync::OnceLock::new();
    D.get_or_init(||{
        let mut raw:Vec<[Q;2]>=Vec::new();
        for rot in 0..4{
            for j in [0,1,2,3,4,5,6,8]{
                let t=q(j,10);let t2=&t*&t;
                let d=q(1,1)+&t2;
                let mut x=(q(1,1)-&t2)/&d;let mut y=q(2,1)*t/&d;
                for _ in 0..rot{let z=x;x=-y;y=z;}
                raw.push([x,y])
            }
        }
        let sec=q(101,100);let threshold=q(2,1)/(&sec*&sec)-q(1,1);
        for i in 0..raw.len(){
            let a=&raw[i];let b=&raw[(i+1)%raw.len()];
            assert_eq!(&a[0]*&a[0]+&a[1]*&a[1],q(1,1));
            assert!(&a[0]*&b[1]-&a[1]*&b[0]>q(0,1));
            assert!(&a[0]*&b[0]+&a[1]*&b[1]>=threshold);
        }
        raw.iter().map(|d|{let v=[rat(&d[0]),rat(&d[1])];Direction{p:v.map(midpoint),v}}).collect()
    })
}
fn dir_bound<const N:usize>(a:[Carry<N>;4],x:[I;4])->(f64,[f64;4],usize,usize){
    let dirs=directions();
    let c=[midpoint(x[0]),midpoint(x[1])];
    let ir=(0..dirs.len()).max_by(|&i,&j|{
        let f=|k:usize|dirs[k].p[0]*c[0]+dirs[k].p[1]*c[1];f(i).total_cmp(&f(j))
    }).unwrap();
    let n=rat(&q(2054,1_000_000));let sec=rat(&q(101,100));
    let r=dirs[ir].v.map(|v|v.mul(n));
    let ac=Carry::constant(rat(&q(1,5))).add(a[0].scale(r[0])).add(a[1].scale(r[1]));
    let xc=rat(&q(1,5)).add(x[0].mul(r[0])).add(x[1].mul(r[1]));
    let mut best=f64::INFINITY;let mut grad=[0.;4];let mut iv=0;
    for(i,d)in dirs.iter().enumerate(){
        let v=d.v.map(|z|z.mul(sec).neg());
        let f=ac.add(a[2].scale(v[0])).add(a[3].scale(v[1]));
        let box_l=xc.add(x[2].mul(v[0])).add(x[3].mul(v[1])).l;
        let h=f.range().l.max(box_l);
        if h<best{best=h;grad=std::array::from_fn(|k|f.g[k].maxabs());iv=i}
    }(best,grad,ir,iv)
}
pub(super) fn directional_tests()->serde_json::Value{
    assert_eq!(directions().len(),32);
    let mut a=[Carry::<4>::constant(I::p(0.));4];a[0].c=I::p(100.);a[2].c=I::p(0.3);
    let x=a.map(|f|f.range());let (h,_,_,_)=dir_bound(a,x);
    assert!(h<=0.1054&&h>0.10);
    // Shared symbol cancellation in a scalar affine objective (exact arithmetic target zero).
    let mut f=Carry::<4>::constant(I::p(0.));f.g[0]=I::p(0.125);
    let g=f.add(f.scale(I::p(-1.))).range();assert!(g.l<=0.&&g.h>=0.&&g.maxabs()<1e-14);
    serde_json::json!({"status":"PASS","directions":32,"secant_factor":"101/100","axis_margin_lower":h,"cancellation_interval":[g.l,g.h]})
}
pub(super) fn directional_step(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<24>,k:usize)->(Reach<24>,serde_json::Value){
    let p=prepare(ops,s);let mut r=None;let mut mask=vec![None;20];let mut oldmask=vec![None;20];let mut attempted=Vec::new();let mut old_fail=false;let mut rescued=0usize;
    for j in (0..20).rev(){
        let m=&mats[j];
        let old=if fast_forward(&p,m){1}else{
            let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
            if fast_forward(rp,m){2}else{0}
        };
        if !old_fail{oldmask[j]=Some(old);}
        if old!=0{mask[j]=Some(old);continue}
        old_fail=true;
        let a=carry_state(m,&p.rel);let x=forward_box(&p,m);
        let (h,grad,ir,iv)=dir_bound(a,x);
        let old_lower=prep_margin(&p,m).max(prep_margin(r.as_ref().unwrap(),m));
        attempted.push(serde_json::json!({"slab":j,"old_lower":old_lower,"directional_lower":h,"gain":(h-old_lower).max(0.),"first4_coeff_abs":grad,"position_direction":ir,"velocity_direction":iv}));
        if h>=0.{mask[j]=Some(3);rescued+=1}else{mask[j]=Some(0);break}
    }
    let mut a=carry_state(end,&p.rel);let bx=state(end,&p.coll);
    let ordinary=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    let bp=prepare_back(ops,s);let x=join_box(ordinary,back_box(&bp,s,end));
    let before=a.map(|v|width(v.r));let slot=4+4*(k%5);
    for j in 0..4{
        for t in slot..slot+4{let v=a[j].g[t].maxabs();a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);}
        let c=midpoint(a[j].r);let r=radius(a[j].r,c);
        a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
    }
    let out=Reach{a,x};let all=mask.iter().all(|v|matches!(v,Some(1..=3)));
    let row=serde_json::json!({"mask":mask,"old_mask":oldmask,"old_all_safe":!old_fail,"all_safe":all,"tightened":true,"ordinary_width":widths4(ordinary),"endpoint_width":widths4(x),"residual_width_before_recenter":before,"endpoint":state_json(&out),"directional_attempts":attempted,"directional_rescued_slabs":rescued});
    (out,row)
}


fn recurrent_advance(ops:&[Op],end:&Mat,s:Reach<24>,k:usize)->Reach<24>{
    let p=prepare(ops,s);
    let mut a=carry_state(end,&p.rel);
    let bx=state(end,&p.coll);
    let ordinary=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    let bp=prepare_back(ops,s);let x=join_box(ordinary,back_box(&bp,s,end));
    let slot=4+4*(k%5);
    for j in 0..4{
        for t in slot..slot+4{let v=a[j].g[t].maxabs();a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);}
        let c=midpoint(a[j].r);let r=radius(a[j].r,c);a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
    }
    Reach{a,x}
}
pub(super) fn fifth_gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->(Vec<Option<u8>>,[f64;4],bool){
    let mut s=init_reach::<24>(b);
    for k in 0..4{s=recurrent_advance(ops,end,s,k)}
    let p=prepare(ops,s);let mut r=None;let mut bp=None;let mut mask=vec![None;20];let mut score=[0.;4];
    for j in (0..20).rev(){
        let m=&mats[j];
        if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s));
        if margin(join_box(forward_box(&p,m),back_box(backp,s,m)),false)>=0.{mask[j]=Some(3);continue}
        let (_,g,_,_)=dir_bound(carry_state(m,&p.rel),forward_box(&p,m));score=g;
        mask[j]=Some(0);break
    }
    (mask,score,bp.is_some())
}


pub(super) fn cheap_fifth_gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4)->Option<Vec<Option<u8>>>{
    let mut s=init_reach::<24>(b);
    for k in 0..4{s=advance_only(ops,end,s,k)}
    let p=prepare(ops,s);
    if margin(forward_box(&p,&mats[19]),false)<0.005{return None}
    let mut mask=vec![None;20];
    for j in (0..20).rev(){
        if !fast_forward(&p,&mats[j]){return None}
        mask[j]=Some(4);
    }
    Some(mask)
}
pub(super) fn resume_fifth_gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4,cheap:bool)->(Vec<Option<u8>>,[f64;4],bool,bool){
    if cheap{if let Some(m)=cheap_fifth_gate(ops,mats,end,b){return(m,[0.;4],false,true)}}
    let(m,g,b)=fifth_gate(ops,mats,end,b);
    (m,g,b,false)
}


fn bits(x:I)->[String;2]{[format!("{:016x}",x.l.to_bits()),format!("{:016x}",x.h.to_bits())]}
fn cache_state(s:Reach<24>)->serde_json::Value{
    serde_json::json!({"box":s.x.map(bits),"affine":s.a.map(|v|serde_json::json!({"center":bits(v.c),"generators":v.g.map(bits),"residual":bits(v.r)}))})
}
fn finish6(s:Reach<24>,p:&Prepared<24>,end:&Mat,bp:Option<&BPrepared>)->Reach<24>{
    let mut a=carry_state(end,&p.rel);let bx=state(end,&p.coll);
    let x=std::array::from_fn(|j|intersect(a[j].range(),bx[j]));
    let x=if let Some(b)=bp{join_box(x,back_box(b,s,end))}else{x};
    // Sixth transition recycles the first block of four error generators.
    for j in 0..4{
        for t in 4..8{let v=a[j].g[t].maxabs();a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);}
        let c=midpoint(a[j].r);let r=radius(a[j].r,c);a[j].c=a[j].c.add(I::p(c));a[j].g[4+j]=I::p(r);a[j].r=I::p(0.);
    }
    Reach{a,x}
}
pub(super) fn sixth_gate(ops:&[Op],mats:&[Mat],end:&Mat,b:&Box4,cheap:bool)->(Vec<Option<u8>>,[f64;4],bool,bool,serde_json::Value){
    // Skip duplicate ordinary replay for children.
    if cheap{
    let mut s=init_reach::<24>(b);
    for k in 0..5{s=advance_only(ops,end,s,k)}
    let p=prepare(ops,s);
    if margin(forward_box(&p,&mats[19]),false)>=0.005{
        let mut m=vec![None;20];
        for j in (0..20).rev(){if !fast_forward(&p,&mats[j]){break}m[j]=Some(4);}
        if m.iter().all(|v|*v==Some(4)){
            let z=finish6(s,&p,end,None);
            return(m,[0.;4],false,true,serde_json::json!({"mode":"ordinary","t5":cache_state(s),"t6":cache_state(z)}))
        }
    }
    }
    let mut s=init_reach::<24>(b);for k in 0..5{s=recurrent_advance(ops,end,s,k)}
    let p=prepare(ops,s);let mut r=None;let mut bp=None;let mut mask=vec![None;20];let mut score=[0.;4];
    for j in (0..20).rev(){
        let m=&mats[j];
        if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s));
        if margin(join_box(forward_box(&p,m),back_box(backp,s,m)),false)>=0.{mask[j]=Some(3);continue}
        let (_,g,_,_)=dir_bound(carry_state(m,&p.rel),forward_box(&p,m));score=g;mask[j]=Some(0);break
    }
    let used=bp.is_some();
    let z=if mask.iter().all(|v|matches!(v,Some(1..=3))){
        let b=bp.get_or_insert_with(||prepare_back(ops,s));serde_json::json!(cache_state(finish6(s,&p,end,Some(b))))
    }else{serde_json::Value::Null};
    (mask,score,used,false,serde_json::json!({"mode":"recurrent","t5":cache_state(s),"t6":z}))
}

fn decode_interval(v:&serde_json::Value)->Result<I,String>{
    let a=v.as_array().ok_or("interval array")?;if a.len()!=2{return Err("interval size".into())}
    let mut x=[0.;2];
    for i in 0..2{let s=a[i].as_str().ok_or("hex string")?;if s.len()!=16{return Err("hex length".into())}
        x[i]=f64::from_bits(u64::from_str_radix(s,16).map_err(|e|e.to_string())?);}
    if !x[0].is_finite()||!x[1].is_finite()||x[0]>x[1]{return Err("invalid interval".into())}
    Ok(I::new(x[0],x[1]))
}
pub(super) fn load_cached(v:&serde_json::Value)->Result<Reach<24>,String>{
    let a=v["affine"].as_array().ok_or("affine")?;let x=v["box"].as_array().ok_or("box")?;
    if a.len()!=4||x.len()!=4{return Err("state dimension".into())}
    let mut z=[Carry::<24>::constant(I::p(0.));4];let mut b=[I::p(0.);4];
    for i in 0..4{b[i]=decode_interval(&x[i])?;z[i].c=decode_interval(&a[i]["center"])?;z[i].r=decode_interval(&a[i]["residual"])?;
        let g=a[i]["generators"].as_array().ok_or("generators")?;if g.len()!=24{return Err("generator count".into())}
        for k in 0..24{z[i].g[k]=decode_interval(&g[k])?}}
    let s=Reach{a:z,x:b};if cache_state(s)!=*v{return Err("noncanonical state".into())}Ok(s)
}
pub(super) fn replay6(ops:&[Op],end:&Mat,b:&Box4)->Reach<24>{
    let mut s=init_reach::<24>(b);for k in 0..6{s=recurrent_advance(ops,end,s,k)}s
}
pub(super) fn seventh_gate(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<24>)->(Vec<Option<u8>>,[f64;4],serde_json::Value){
    let p=prepare(ops,s);let mut r=None;let mut bp=None;let mut mask=vec![None;20];let mut score=[0.;4];
    for j in (0..20).rev(){
        let m=&mats[j];if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s));
        if margin(join_box(forward_box(&p,m),back_box(backp,s,m)),false)>=0.{mask[j]=Some(3);continue}
        let(_,g,_,_)=dir_bound(carry_state(m,&p.rel),forward_box(&p,m));score=g;mask[j]=Some(0);break
    }
    let z=if mask.iter().all(|v|matches!(v,Some(1..=3))){
        let b=bp.get_or_insert_with(||prepare_back(ops,s));
        let mut a=carry_state(end,&p.rel);let bx=state(end,&p.coll);
        let x=join_box(std::array::from_fn(|j|intersect(a[j].range(),bx[j])),back_box(b,s,end));
        // Absolute step k=6: ring block 8..11, never touch the four initial symbols.
        for j in 0..4{for t in 8..12{let v=a[j].g[t].maxabs();a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);}
            let c=midpoint(a[j].r);let r=radius(a[j].r,c);a[j].c=a[j].c.add(I::p(c));a[j].g[8+j]=I::p(r);a[j].r=I::p(0.);}
        cache_state(Reach{a,x})
    }else{serde_json::Value::Null};
    (mask,score,z)
}
pub(super) fn seventh_bounds(ops:&[Op],mats:&[Mat],s:Reach<24>)->Vec<String>{
    let p=prepare(ops,s);let r=prepare(ops,reset::<4>(s.x));let bp=prepare_back(ops,s);
    mats.iter().map(|m|format!("{:016x}",prep_margin(&p,m).max(prep_margin(&r,m)).max(margin(join_box(forward_box(&p,m),back_box(&bp,s,m)),false)).to_bits())).collect()
}


fn recycle_block(mut a:[Carry<24>;4],slot:usize)->[Carry<24>;4]{
    assert!(slot>=4&&slot<=20&&slot%4==0);
    for j in 0..4{
        for t in slot..slot+4{let v=a[j].g[t].maxabs();a[j].r=a[j].r.add(I::new(-v,v));a[j].g[t]=I::p(0.);}
        let c=midpoint(a[j].r);let r=radius(a[j].r,c);a[j].c=a[j].c.add(I::p(c));a[j].g[slot+j]=I::p(r);a[j].r=I::p(0.);
    }a
}
fn exact_check(a:[Carry<24>;4],b:[Carry<24>;4])->bool{
    let f=|x:f64|Q::from_float(x).unwrap();
    for j in 0..4{
        for t in 0..24{
            if !(12..16).contains(&t){if bits(a[j].g[t])!=bits(b[j].g[t]){return false}}
            else if t!=12+j&&(b[j].g[t].l!=0.||b[j].g[t].h!=0.){return false}
        }
        if b[j].r.l!=0.||b[j].r.h!=0.{return false}
        let rr=b[j].g[12+j];if rr.l!=rr.h||rr.l<0.{return false}
        let sum:Q=(12..16).map(|t|f(a[j].g[t].maxabs())).sum();
        let lo=f(a[j].c.l)+f(a[j].r.l)-&sum;let hi=f(a[j].c.h)+f(a[j].r.h)+&sum;
        if f(b[j].c.l)-f(rr.l)>lo||f(b[j].c.h)+f(rr.h)<hi{return false}
        if f(rr.l)<sum+(f(a[j].r.h)-f(a[j].r.l))/q(2,1){return false}
    }true
}
pub(super) fn ring_preflight(v:&serde_json::Value)->R<bool>{
    let s=load_cached(v)?;let good=recycle_block(s.a,12);
    if !exact_check(s.a,good){return Err("correct ring block failed exact reference".into())}
    Ok(!exact_check(s.a,recycle_block(s.a,8)))
}
pub(super) fn ring_synthetic()->bool{
    let a=std::array::from_fn(|j|{
        let mut a=Carry::<24>::constant(I::new(j as f64,j as f64+0.125));a.r=I::new(-0.25,0.5);
        for t in 0..24{let x=(1+j*24+t)as f64/128.;a.g[t]=I::new(-x,x*0.5);}
        a
    });
    exact_check(a,recycle_block(a,12))&&!exact_check(a,recycle_block(a,8))&&!exact_check(a,recycle_block(a,16))
}

pub(super) fn eighth_gate(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<24>)->(Vec<Option<u8>>,[f64;4],serde_json::Value){
    let p=prepare(ops,s);let mut r=None;let mut bp=None;let mut mask=vec![None;20];let mut score=[0.;4];
    for j in (0..20).rev(){
        let m=&mats[j];if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s));
        if margin(join_box(forward_box(&p,m),back_box(backp,s,m)),false)>=0.{mask[j]=Some(3);continue}
        let(_,g,_,_)=dir_bound(carry_state(m,&p.rel),forward_box(&p,m));score=g;mask[j]=Some(0);break
    }
    let z=if mask.iter().all(|v|matches!(v,Some(1..=3))){
        let b=bp.get_or_insert_with(||prepare_back(ops,s));
        let mut a=carry_state(end,&p.rel);let bx=state(end,&p.coll);
        let x=join_box(std::array::from_fn(|j|intersect(a[j].range(),bx[j])),back_box(b,s,end));
        a=recycle_block(a,12);
        cache_state(Reach{a,x})
    }else{serde_json::Value::Null};
    (mask,score,z)
}


pub(super) fn propagated_ring_check(ops:&[Op],end:&Mat,s:Reach<24>)->bool{
    let p=prepare(ops,s);let a=carry_state(end,&p.rel);
    assert!(exact_check(a,recycle_block(a,12)));
    !exact_check(a,recycle_block(a,8))
}

pub(super) fn replay7(ops:&[Op],end:&Mat,b:&Box4)->Reach<24>{
    let mut s=init_reach::<24>(b);for k in 0..7{s=recurrent_advance(ops,end,s,k)}s
}

fn exact_check9(a:[Carry<24>;4],b:[Carry<24>;4])->bool{
    let f=|x:f64|Q::from_float(x).unwrap();
    for j in 0..4{
        for t in 0..24{
            if !(16..20).contains(&t){if bits(a[j].g[t])!=bits(b[j].g[t]){return false}}
            else if t!=16+j&&(b[j].g[t].l!=0.||b[j].g[t].h!=0.){return false}
        }
        if b[j].r.l!=0.||b[j].r.h!=0.{return false}
        let rr=b[j].g[16+j];if rr.l!=rr.h||rr.l<0.{return false}
        let sum:Q=(16..20).map(|t|f(a[j].g[t].maxabs())).sum();
        let lo=f(a[j].c.l)+f(a[j].r.l)-&sum;let hi=f(a[j].c.h)+f(a[j].r.h)+&sum;
        if f(b[j].c.l)-f(rr.l)>lo||f(b[j].c.h)+f(rr.h)<hi{return false}
        if f(rr.l)<sum+(f(a[j].r.h)-f(a[j].r.l))/q(2,1){return false}
    }true
}


pub(super) fn ring9_preflight(v:&serde_json::Value)->R<[bool;2]>{
    let s=load_cached(v)?;assert!(exact_check9(s.a,recycle_block(s.a,16)));
    Ok([!exact_check9(s.a,recycle_block(s.a,12)),!exact_check9(s.a,recycle_block(s.a,20))])
}
pub(super) fn ring9_synthetic()->bool{
    let a=std::array::from_fn(|j|{
        let mut a=Carry::<24>::constant(I::new(j as f64,j as f64+0.125));a.r=I::new(-0.25,0.5);
        for t in 0..24{let x=(1+j*24+t)as f64/128.;a.g[t]=I::new(-x,x*0.5);}
        a
    });
    exact_check9(a,recycle_block(a,16))&&!exact_check9(a,recycle_block(a,12))&&!exact_check9(a,recycle_block(a,20))
}

pub(super) fn ninth_gate(ops:&[Op],mats:&[Mat],end:&Mat,s:Reach<24>)->(Vec<Option<u8>>,[f64;4],serde_json::Value){
    let p=prepare(ops,s);let mut r=None;let mut bp=None;let mut mask=vec![None;20];let mut score=[0.;4];
    for j in (0..20).rev(){
        let m=&mats[j];if fast_forward(&p,m){mask[j]=Some(1);continue}
        let rp=r.get_or_insert_with(||prepare(ops,reset::<4>(s.x)));
        if fast_forward(rp,m){mask[j]=Some(2);continue}
        let backp=bp.get_or_insert_with(||prepare_back(ops,s));
        if margin(join_box(forward_box(&p,m),back_box(backp,s,m)),false)>=0.{mask[j]=Some(3);continue}
        let(_,g,_,_)=dir_bound(carry_state(m,&p.rel),forward_box(&p,m));score=g;mask[j]=Some(0);break
    }
    let z=if mask.iter().all(|v|matches!(v,Some(1..=3))){
        let b=bp.get_or_insert_with(||prepare_back(ops,s));
        let mut a=carry_state(end,&p.rel);let bx=state(end,&p.coll);
        let x=join_box(std::array::from_fn(|j|intersect(a[j].range(),bx[j])),back_box(b,s,end));
        a=recycle_block(a,16);
        cache_state(Reach{a,x})
    }else{serde_json::Value::Null};
    (mask,score,z)
}



pub(super) fn propagated_ring9_check(ops:&[Op],end:&Mat,s:Reach<24>)->[bool;2]{
    let p=prepare(ops,s);let a=carry_state(end,&p.rel);
    assert!(exact_check9(a,recycle_block(a,16)));
    [!exact_check9(a,recycle_block(a,12)),!exact_check9(a,recycle_block(a,20))]
}

pub(super) fn replay8(ops:&[Op],end:&Mat,b:&Box4)->Reach<24>{let mut s=init_reach::<24>(b);for k in 0..8{s=recurrent_advance(ops,end,s,k)}s}
