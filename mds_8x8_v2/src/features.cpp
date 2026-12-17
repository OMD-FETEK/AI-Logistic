#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <string>
#include <cstring>
using namespace std;
using B=unsigned char;
int N;
B mul[256][256],inv[256],wt[256];
int rank8(B a[8][8]){
 int k=0;
 for(int j=0;j<N;j++){
  int i=k;while(i<N&&!a[i][j])i++;
  if(i==N)continue;
  swap(a[k],a[i]);
  for(int u=k+1;u<N;u++)if(a[u][j]){
    B f=mul[a[u][j]][inv[a[k][j]]];
    for(int z=j;z<N;z++)a[u][z]^=mul[f][a[k][z]];
  }
  k++;
 }
 return k;
}
struct Stats{
 int lo=100,hi=0,n=0;double s=0,q=0;
 void add(int v){lo=min(lo,v);hi=max(hi,v);n++;s+=v;q+=v*v;}
 void out() const {cout<<','<<lo<<','<<hi<<','<<s/n<<','<<sqrt(max(0.,q/n-s/n*s/n));}
};
int main(int argc,char**argv){
 int p=stoi(argv[1],nullptr,16);
 int w=p<256?4:8,q=1<<w;
 for(int i=0;i<q;i++){
  wt[i]=__builtin_popcount(i);
  for(int j=0;j<q;j++){
   int x=i,v=0;
   for(int b=j;b;b>>=1){if(b&1)v^=x;x*=2;if(x>=q)x^=p;}
   mul[i][j]=v;if(v==1)inv[i]=j;
  }
 }
 string s;cout.precision(10);
 cout<<"ones,distinct,mode,entropy,rank_plus_I,trace_w,invol,W";
 for(string g:{"row_unique","col_unique","byte","row","d1","d2","d3"})cout<<","<<g<<"_min,"<<g<<"_max,"<<g<<"_mean,"<<g<<"_sd";
 cout<<'\n';
 while(cin>>s){
  N=s.size()==32?4:8;
  B a[8][8],t[8][8];int hist[256]={},tr=0;Stats ru,cu,byte,row,d1,d2,d3;
  uint64_t cols[64]={};int rows[64]={},W=0;
  for(int i=0;i<N;i++)for(int j=0;j<N;j++){
   B v=a[i][j]=stoi(s.substr(2*(i*N+j),2),nullptr,16);
   hist[v]++;byte.add(wt[v]);if(i==j)tr^=v;
   for(int b=0;b<w;b++){
    B z=mul[v][1<<b];cols[w*j+b]|=uint64_t(z)<<(w*i);
    for(int k=0;k<w;k++)rows[w*i+k]+=(z>>k)&1;
   }
  }
  int distinct=0,mode=0;double h=0;
  for(int n:hist)if(n){distinct++;mode=max(mode,n);h-=double(n)/(N*N)*log2(double(n)/(N*N));}
  bool invol=true;
  for(int i=0;i<N;i++){
   bool r[256]={},c[256]={};int nr=0,nc=0;
   for(int j=0;j<N;j++){
    if(!r[a[i][j]])nr++;
    if(!c[a[j][i]])nc++;
    r[a[i][j]]=c[a[j][i]]=true;
    t[i][j]=a[i][j]^(i==j);
    B u=0;for(int k=0;k<N;k++)u^=mul[a[i][k]][a[k][j]];
    if(u!=(i==j))invol=false;
   }ru.add(nr);cu.add(nc);
  }
  for(int i=0;i<N*w;i++){
   row.add(rows[i]);W+=rows[i];d1.add(__builtin_popcountll(cols[i]));
   for(int j=0;j<i;j++){
    auto u=cols[i]^cols[j];d2.add(__builtin_popcountll(u));
    for(int k=0;k<j;k++)d3.add(__builtin_popcountll(u^cols[k]));
   }
  }
  cout<<hist[1]<<','<<distinct<<','<<mode<<','<<h<<','<<rank8(t)<<','<<int(wt[tr])<<','<<invol<<','<<W;
  for(auto &v:{ru,cu,byte,row,d1,d2,d3})v.out();
  cout<<'\n';
 }
 return 0;
}
