#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
using namespace std;
using B=unsigned char;
static B m[256][256],inv[256];
struct Minor{int n,at[8],prev[8];};
vector<Minor> dp;
extern "C" void setup(int p){
 for(int i=0;i<256;i++)for(int j=0;j<256;j++){
  int a=i,v=0;
  for(int x=j;x;x>>=1){if(x&1)v^=a;a=(a<<1)^((a&128)?p:0);}
  m[i][j]=v;if(v==1)inv[i]=j;
 }
 static int id[256][256];dp.clear();
 for(int k=1;k<=8;k++)for(int r=1;r<256;r++)if(__builtin_popcount(r)==k)
 for(int c=1;c<256;c++)if(__builtin_popcount(c)==k){
  Minor t={};int i=__builtin_ctz(r);
  for(int j=0;j<8;j++)if(c&(1<<j)){
   t.at[t.n]=8*i+j;t.prev[t.n]=id[r^(1<<i)][c^(1<<j)];t.n++;
  }
  dp.push_back(t);id[r][c]=dp.size();
 }
}
extern "C" int mds(const B*a){
 B v[12870];v[0]=1;int u=1;
 for(const auto &t:dp){
  B z=0;
  for(int j=0;j<t.n;j++)z^=m[a[t.at[j]]][v[t.prev[j]]];
  if(!z)return 0;
  v[u++]=z;
 }
 return u==12870;
}
// Multiset of cross ratios on ordered pairs of rows and columns.
// Unchanged by row/column permutation and nonzero diagonal factors.
extern "C" void key(const B*a,unsigned short *hist){
 memset(hist,0,512);
 for(int i=0;i<8;i++)for(int j=0;j<i;j++){
  B u[8];for(int k=0;k<8;k++)u[k]=m[a[8*i+k]][inv[a[8*j+k]]];
  for(int k=0;k<8;k++)for(int l=0;l<8;l++)if(l!=k)hist[m[u[k]][inv[u[l]]]]++;
 }
}
