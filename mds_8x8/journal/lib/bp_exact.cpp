// Boyar-Peralta distance updates and lexicographic tie rule of Kranz et al.
// Exact search for shortest support pairs, with no depth or time cutoff.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <iostream>
#include <fstream>
#include <string>
#include <cassert>
#include <cstdio>
#include <chrono>
using namespace std;
using U=uint64_t;
constexpr int MAX=4160;
U T[64],base[MAX],bit;
int N,M,sz,len[64],pick[64];
vector<int> bybit[64];
U neighbors[64];
int banned[MAX],maxwt=1;
vector<vector<U>> pairs;
vector<pair<int,int>> ops;
uint64_t nodes=0;
// Necessary membership tests for two- and three-signal sums. Collisions only
// trigger extra search. Never accept a solution based on membership alone.
static U triples[1<<22],doubles[1<<14];
inline unsigned hash28(U x){
 x^=x>>31;x*=0x9e3779b97f4a7c15ULL;return x>>36;
}
void update_filter(U v){
 for(int i=0;i<sz;i++){
  U y=v^base[i];unsigned h=hash28(y)>>8;
  doubles[h>>6]|=U(1)<<(h&63);
  for(int j=0;j<i;j++){
   unsigned z=hash28(y^base[j]);triples[z>>6]|=U(1)<<(z&63);
  }
 }
}
int weight(U v){return __builtin_popcountll(v);}
int low(U v){return __builtin_ctzll(v);}
void mark(int n){
 for(int a=0;a<n;a++)for(int b=0;b<a;b++){
  int i=pick[a],j=pick[b];if(i<j)swap(i,j);pairs[i][j]|=bit;
 }
}
void enumerate(U x,int need,int depth){
 nodes++;
 if(!need){if(x==0)mark(depth);return;}
 if(!x||weight(x)>need*maxwt)return;
 if(need==3){unsigned h=hash28(x);if(!((triples[h>>6]>>(h&63))&1))return;}
 if(need==2){unsigned h=hash28(x)>>8;if(!((doubles[h>>6]>>(h&63))&1))return;}
 int p=low(x);
 if(need==1){
  for(int i:bybit[p])if(base[i]==x&&!banned[i]){pick[depth]=i;mark(depth+1);return;}
  return;
 }
 // A set of bits no two of which any single base vector can cover.
 U left=x;int lb=0;
 while(left){
  int q=low(left);left&=~neighbors[q];
  if(++lb>need)return;
 }
 // Every solution must contain a signal covering a fixed unsatisfied bit.
 // Branch on its first such signal, so every subset is visited only once.
 for(U r=x;r;r&=r-1){
  int q=low(r);if(bybit[q].size()<bybit[p].size())p=q;
 }
 for(int i:bybit[p]){
  if(!banned[i]){
   banned[i]=depth+1;pick[depth]=i;
   enumerate(x^base[i],need-1,depth+1);
  }
 }
 for(int i:bybit[p])if(banned[i]==depth+1)banned[i]=0;
}
void add(U v){
 update_filter(v);
 pairs.emplace_back(sz,0);
 for(U z=v;z;z&=z-1){int i=low(z);bybit[i].push_back(sz);neighbors[i]|=v;}
 maxwt=max(maxwt,weight(v));base[sz++]=v;
}
pair<int,int> choose(){
 for(int t=0;t<M;t++)if(len[t]==2){
  for(int i=0;i<sz;i++)for(int j=i+1;j<sz;j++)if((base[i]^base[j])==T[t])return {i,j};
  abort();
 }
 int a=-1,b=-1,gain=0,cost=0;
 for(int i=0;i<sz;i++)for(int j=i+1;j<sz;j++){
  U mask=pairs[j][i];int k=weight(mask);
  if(k<gain||!k)continue;
  int loss=0;
  for(U v=mask;v;v&=v-1)loss+=2*len[low(v)]-3;
  if(k>gain||loss<cost){gain=k;cost=loss;a=i;b=j;}
 }
 assert(a>=0);return {a,b};
}
string checkpoint;
void persist(){
 ofstream out(checkpoint+".tmp",ios::binary);
 out.write((char*)len,sizeof(len));
 for(auto &v:pairs)out.write((char*)v.data(),v.size()*sizeof(U));
 for(auto [i,j]:ops)out<<i<<" "<<j<<"\n";
 out.flush();assert(out.good());out.close();
 rename((checkpoint+".tmp").c_str(),checkpoint.c_str());
}
int main(int argc,char **argv){
 checkpoint=argv[1];
 int count;cin>>count>>M>>N;assert(N<=64&&M<=64&&count==1);
 for(int i=0;i<N;i++)add(U(1)<<i);
 for(int t=0;t<M;t++){
  bit=U(1)<<t;
  for(int i=0;i<N;i++){int x;cin>>x;if(x){T[t]|=U(1)<<i;pick[len[t]++]=i;}}
  mark(len[t]);
 }
 // Versioned replay: restore all pair masks and the committed gate list.
 ifstream in(checkpoint,ios::binary|ios::ate);
 if(in.good()){
  auto size=in.tellg();in.seekg(0);in.read((char*)len,sizeof(len));
  for(int s=N;s<MAX;s++){
   long long pos=sizeof(len)+4LL*s*(s-1);
   if(pos>size)break;
   in.seekg(pos);bool valid=true;vector<pair<int,int>> temp;
   for(int j=N;j<s;j++){
    int x,y;if(!(in>>x>>y)||x<0||y>=j||x>=y){valid=false;break;}
    temp.emplace_back(x,y);
   }
   if(valid && in.tellg()==size-(s==N?streamoff(0):streamoff(1))){
    ops=temp;for(auto [x,y]:ops)add(base[x]^base[y]);break;
   }
   in.clear();
  }
  assert(sz>N);
  in.clear();in.seekg(sizeof(len));for(auto &v:pairs)in.read((char*)v.data(),v.size()*sizeof(U));
  assert(in.good());
 }
 auto t0=chrono::steady_clock::now();
 while(*max_element(len,len+M)>1){
  auto [i,j]=choose();U v=base[i]^base[j],improve=pairs[j][i];
  assert(find(base,base+sz,v)==base+sz&&v);
  for(auto &row:pairs)for(U &a:row)a&=~improve;
  pairs.emplace_back(sz,0);
  pick[0]=sz;
  for(int t=0;t<M;t++){
   bit=U(1)<<t;
   if(improve&bit)len[t]--;
   if(len[t]>1)enumerate(T[t]^v,len[t]-1,1);
  }
  auto row=std::move(pairs.back());pairs.pop_back();add(v);pairs.back()=std::move(row);
  ops.emplace_back(i,j);persist();
  cerr<<ops.size()<<" "<<*max_element(len,len+M)<<" "<<nodes<<" "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<endl;
 }
 for(int i=0;i<(int)ops.size();i++)cout<<"x"<<N+i<<" = x"<<ops[i].first<<" + x"<<ops[i].second<<"\n";
 for(int t=0;t<M;t++){
  int i=find(base,base+sz,T[t])-base;assert(i<sz);
  cout<<"y"<<t<<" = x"<<i<<"\n";
 }
}
