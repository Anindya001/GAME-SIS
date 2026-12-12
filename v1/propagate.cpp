// Periodic CTMC with labelled legs. Rows store only states reachable before a test.
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <cmath>
#include <map>
#include <cassert>
using namespace std;
using V=vector<double>;
struct Pattern{
 int n; vector<int> begin,to;
 Pattern(int n):n(n){
  for(int i=0;i<n;i++){
   begin.push_back(to.size());
   for(int j=0;j<n;j++){
    int x=i,y=j;
    for(;x;x/=5,y/=5)if(x%5>=2 && x%5!=y%5)break;
    if(!x)to.push_back(j);
   }
  }begin.push_back(to.size());
 }
};
struct Op{V P,R;};
struct Solver{
 const Pattern &s; int n,m,N; V Q,R; double nu;
 map<double,Op> cache;
 Solver(const Pattern &s,int m,int N,const double* q,const double* r):
 s(s),n(s.n),m(m),N(N),Q(s.to.size()),R(r,r+n*m),nu(0){
  for(int i=0;i<n;i++){
   nu=max(nu,-q[i*n+i]);
   for(int a=s.begin[i];a<s.begin[i+1];a++)Q[a]=q[i*n+s.to[a]];
  }
 }
 // For A,B supported on the same reachability relation, compute A B.
 void prod(const V &A,const V &B,V &C){
  double t[625]={};
  for(int i=0;i<n;++i){
   for(int a=s.begin[i];a<s.begin[i+1];a++){
    int j=s.to[a];double x=A[a];
    if(x==0.)continue;
    for(int b=s.begin[j];b<s.begin[j+1];b++)t[s.to[b]]+=x*B[b];
   }
   for(int a=s.begin[i];a<s.begin[i+1];a++){C[a]=t[s.to[a]];t[s.to[a]]=0;}
  }
 }
 const Op& op(double h){
  auto it=cache.find(h);if(it!=cache.end())return it->second;
  // Scaling and squaring. Evaluate exp(hQ) and the mean occupancy operator
  // using the same powers, with weights 1/k! and 1/(k+1)! respectively.
  int steps=0; double t=h;
  while(nu*t>.14){steps++;t*=.5;}
  V p(Q.size()),avg(Q.size()),power(Q),w(Q.size());
  for(int i=0;i<n;i++)for(int a=s.begin[i];a<s.begin[i+1];a++){
   power[a]*=t; p[a]=avg[a]=(i==s.to[a]);
  }
  for(int l=1;l<=14;l++){
   for(size_t a=0;a<p.size();a++){p[a]+=power[a];avg[a]+=power[a]/(l+1);}
   if(l<14){prod(Q,power,w);for(size_t a=0;a<p.size();a++)power[a]=w[a]*(t/(l+1));}
  }
  V H(n*m),tmp(n*m);
  for(int i=0;i<n;i++)for(int a=s.begin[i];a<s.begin[i+1];a++)
   for(int j=0;j<m;j++)H[i*m+j]+=avg[a]*t*R[s.to[a]*m+j];
  for(int k=0;k<steps;k++){
   tmp=H;
   for(int i=0;i<n;i++)for(int a=s.begin[i];a<s.begin[i+1];a++)
    for(int j=0;j<m;j++)tmp[i*m+j]+=p[a]*H[s.to[a]*m+j];
   H.swap(tmp);prod(p,p,w);p.swap(w);
   for(int i=0;i<n;i++){
    double z=accumulate(p.begin()+s.begin[i],p.begin()+s.begin[i+1],0.);
    assert(abs(z-1)<1.e-11);
    for(int a=s.begin[i];a<s.begin[i+1];a++)p[a]/=z;
   }
  }
  assert(*min_element(p.begin(),p.end())>-1e-13);
  return cache.emplace(h,Op{move(p),move(H)}).first->second;
 }
 void run(int L,int ts,int tp,int enh,double*out){
  V p(n),last(n),w(n),loss(m);p[0]=1.;
  int periods=12*L/ts;
  vector<pair<const Op*,const Op*>> pairs;
  vector<int> kinds;
  for(int i=1;i<=periods;i++){
   int kind=i==periods?2:(i%(tp/ts)==0?1:0);kinds.push_back(kind);
   double h=kind==2?2+enh:(kind==1?1+.5*enh:.25+.15*enh);
   pairs.push_back({&op(ts*730.-N*h),&op(h)});
  }
  auto apply=[&](const Op&T,int stage){
   fill(w.begin(),w.end(),0.);
   for(int i=0;i<n;i++){
    double x=p[i]; if(x==0.)continue;
    for(int a=s.begin[i];a<s.begin[i+1];a++)w[s.to[a]]+=x*T.P[a];
    for(int j=stage;j<m;j+=N+1)loss[j]+=x*T.R[i*m+j];
   }p.swap(w);
  };
  for(int k=0;k<100;k++){
   last=p;fill(loss.begin(),loss.end(),0.);
   for(int i=0;i<periods;i++){
    apply(*pairs[i].first,0);
    int stride=n;
    for(int leg=0;leg<N;leg++){
     apply(*pairs[i].second,leg+1);
     stride/=5;
     for(int b=0;b<n;b+=5*stride)for(int a=b;a<b+stride;a++){
      for(int x=1;x<5;x++)if(kinds[i]==2||x==2||(x==3&&kinds[i]==1)){
       int mark=a+x*stride;
       double f=p[mark]*(kinds[i]==2&&x>1?.99:1.);
       p[mark]-=f;p[a]+=f;
      }
      double induced=p[a]*.0001;p[a]-=induced;p[a+4*stride]+=induced;
     }
    }
   }
   double z=accumulate(p.begin(),p.end(),0.),err=0;
   assert(abs(z-1)<5.e-10 && *min_element(p.begin(),p.end())>-1e-12);
   for(int i=0;i<n;i++){p[i]/=z;err+=abs(p[i]-last[i]);}
   if(err<2.e-12){
    for(int j=0;j<m;j+=N+1)out[j/(N+1)]=accumulate(loss.begin()+j,loss.begin()+j+N+1,0.)/(L*8760.);
    return;
   }
  }assert(false);
 }
};
extern "C" void evaluate(int N,int m,int nr,double*q,double*r,int*plans,double*out){
 static Pattern small(125),big(625);
 assert(N==3 || N==4);
 Solver solver(N==3?small:big,m,N,q,r);
 for(int i=0;i<nr;i++,plans+=4,out+=m/(N+1))solver.run(plans[0],plans[1],plans[2],plans[3],out);
}
