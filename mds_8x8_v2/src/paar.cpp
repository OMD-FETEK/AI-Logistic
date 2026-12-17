#include <iostream>
#include <string>
#include <vector>
#include <queue>
#include <cstdint>
#include <chrono>
using namespace std;
using U=uint64_t;
int main(int argc,char **argv){
 int p=stoi(argv[1],nullptr,16); int w=p<256?4:8; int lut[256][8];
 for(int i=0;i<(1<<w);i++){
  int v=i;for(int j=0;j<w;j++){lut[i][j]=v;v=2*v^((v&(1<<(w-1)))?p:0);}
 }
 string s;
 cout<<"direct,paar,ns_direct,ns_paar\n";
 while(cin>>s){
  int N=s.size()==32?4:8,L=N*w;
  unsigned char a[64];for(int i=0;i<N*N;i++)a[i]=stoi(s.substr(2*i,2),nullptr,16);
  auto t0=chrono::steady_clock::now();
  U loc[4160]={}; int direct=-L;
  for(int j=0;j<L;j++){
   for(int i=0;i<N;i++)loc[j]|=U(lut[a[i*N+j/w]][j%w])<<(w*i);
   direct+=__builtin_popcountll(loc[j]);
  }
  auto t1=chrono::steady_clock::now();
  int count=direct,n=L;
  // Lexicographic Paar1. A stale intersection can only shrink.
  vector<uint32_t> heap;heap.reserve(8192);
  auto encode=[](int c,int x,int y){return (uint32_t(c-1)<<26)|((8191-x)<<13)|(8191-y);};
  for(int x=0;x<L;x++)for(int y=x+1;y<L;y++){
   int c=__builtin_popcountll(loc[x]&loc[y]);if(c>1)heap.push_back(encode(c,x,y));
  }
  make_heap(heap.begin(),heap.end());
  auto add=[&](int c,int x,int y){if(c>1){heap.push_back(encode(c,x,y));push_heap(heap.begin(),heap.end());}};
  while(!heap.empty()){
   pop_heap(heap.begin(),heap.end());auto e=heap.back();heap.pop_back();
   int x=8191-((e>>13)&8191),y=8191-(e&8191);
   U shared=loc[x]&loc[y];int c=__builtin_popcountll(shared);
   if(c!=int(e>>26)+1){add(c,x,y);continue;}
   count-=c-1;loc[x]^=shared;loc[y]^=shared;loc[n]=shared;
   for(int z=0;z<n;z++)add(__builtin_popcountll(loc[z]&shared),z,n);
   n++;
  }
  auto t2=chrono::steady_clock::now();
  cout<<direct<<','<<count<<','<<chrono::duration_cast<chrono::nanoseconds>(t1-t0).count()<<','<<chrono::duration_cast<chrono::nanoseconds>(t2-t1).count()<<'\n';
 }
}
