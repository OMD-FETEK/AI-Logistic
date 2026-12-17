// No recursive substitutions or calls to the label generator.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t;
struct Edge {int count,i,j;};
int main(int argc,char** argv){
 int poly=stoi(argv[1],nullptr,16);
 string s;
 cout.precision(12);
 cout<<"reuse_mean,reuse_sd,reuse_peak,reuse_q95,matching_gain,peak_degree,degree_sd,conflict_rate,jaccard_mean,jaccard_sd\n";
 while(cin>>s){
  int N=s.size()==32?4:8,w=poly<256?4:8,L=N*w,pairs=L*(L-1)/2;
  U col[64]={};
  for(int k=0;k<N*N;k++){
   int v=stoi(s.substr(2*k,2),nullptr,16);
   for(int b=0;b<w;b++){
    col[(k%N)*w+b]|=U(v)<<(w*(k/N));
    v=2*v^((v&(1<<(w-1)))?poly:0);
   }
  }
  vector<Edge> edges;edges.reserve(pairs);
  double sum=0,sq=0,js=0,jq=0;
  for(int i=0;i<L;i++)for(int j=i+1;j<L;j++){
   int c=__builtin_popcountll(col[i]&col[j]);
   double ratio=double(c)/__builtin_popcountll(col[i]|col[j]);
   sum+=c;sq+=c*c;js+=ratio;jq+=ratio*ratio;
   edges.push_back({c,i,j});
  }
  stable_sort(edges.begin(),edges.end(),[](Edge a,Edge b){return a.count>b.count;});
  int degree[64]={},gain=0,n=0,peak=0; U used=0;
  int q=edges[pairs/20].count;
  for(auto [c,i,j]:edges){
   if(c>=q){degree[i]++;degree[j]++;n++;}
   U bits=(U(1)<<i)|(U(1)<<j);
   if(!(bits&used)&&c>1){used|=bits;gain+=c-1;}
  }
  double clash=0,ds=0;
  for(int d:degree){peak=max(peak,d);clash+=d*(d-1);ds+=d*d;}
  auto sd=[](double x,double xx,int n){return sqrt(max(0.,xx/n-(x/n)*(x/n)));};
  cout<<sum/pairs<<','<<sd(sum,sq,pairs)<<','<<edges[0].count<<','<<q<<','<<gain<<','<<peak<<','<<sd(2*n,ds,L)<<','<<clash/(n*(n-1.))<<','<<js/pairs<<','<<sd(js,jq,pairs)<<'\n';
 }
}
