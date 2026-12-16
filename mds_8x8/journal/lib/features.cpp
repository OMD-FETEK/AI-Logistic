#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <string>
#include <cstring>
using namespace std;
using B=unsigned char;
B mul[256][256],inv[256],wt[256];
int rank8(B a[8][8]){
 int k=0;
 for(int j=0;j<8;j++){
  int i=k;while(i<8&&!a[i][j])i++;
  if(i==8)continue;
  swap(a[k],a[i]);
  for(int u=k+1;u<8;u++)if(a[u][j]){
    B f=mul[a[u][j]][inv[a[k][j]]];
    for(int z=j;z<8;z++)a[u][z]^=mul[f][a[k][z]];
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
 for(int i=0;i<256;i++){
  wt[i]=__builtin_popcount(i);
  for(int j=0;j<256;j++){
   int x=i,v=0;
   for(int b=j;b;b>>=1){if(b&1)v^=x;x*=2;if(x>=256)x^=p;}
   mul[i][j]=v;if(v==1)inv[i]=j;
  }
 }
 string s;cout.precision(10);
 cout<<"ones,distinct,mode,entropy,rank_plus_I,trace_w,invol,W";
 for(string g:{"row_unique","col_unique","byte","row","d1","d2","d3"})cout<<","<<g<<"_min,"<<g<<"_max,"<<g<<"_mean,"<<g<<"_sd";
 cout<<'\n';
 while(cin>>s){
  B a[8][8],t[8][8];int hist[256]={},tr=0;Stats ru,cu,byte,row,d1,d2,d3;
  uint64_t cols[64]={};int rows[64]={},W=0;
  for(int i=0;i<8;i++)for(int j=0;j<8;j++){
   B v=a[i][j]=stoi(s.substr(i*16+j*2,2),nullptr,16);
   hist[v]++;byte.add(wt[v]);if(i==j)tr^=v;
   for(int b=0;b<8;b++){
    B z=mul[v][1<<b];cols[8*j+b]|=uint64_t(z)<<(8*i);
    for(int k=0;k<8;k++)rows[8*i+k]+=(z>>k)&1;
   }
  }
  int distinct=0,mode=0;double h=0;
  for(int n:hist)if(n){distinct++;mode=max(mode,n);h-=n/64.*log2(n/64.);}
  bool invol=true;
  for(int i=0;i<8;i++){
   bool r[256]={},c[256]={};int nr=0,nc=0;
   for(int j=0;j<8;j++){
    if(!r[a[i][j]])nr++;
    if(!c[a[j][i]])nc++;
    r[a[i][j]]=c[a[j][i]]=true;
    t[i][j]=a[i][j]^(i==j);
    B u=0;for(int k=0;k<8;k++)u^=mul[a[i][k]][a[k][j]];
    if(u!=(i==j))invol=false;
   }ru.add(nr);cu.add(nc);
  }
  for(int i=0;i<64;i++){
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
