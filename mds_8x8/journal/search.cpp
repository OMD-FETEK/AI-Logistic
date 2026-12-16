// Low-cost extension of Sim et al. §§4.1,5.2 and Liu & Sim §5.1.
// Stream valid matrices in complete row cost order until the reader stops.
// Cost per coefficient is the number of ones of its multiplication map minus 8.
#include "lib/validate.cpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
using Row = array<B,8>;
int weight[256], idx[256], orderOf[256];
bool had;
Row row;
void emit(const Row& r, int type, int cost){
 B a[64];
 for(int i=0;i<8;i++)for(int j=0;j<8;j++)a[8*i+j]=r[had?(i^j):((i+j)%8)];
 if(!mds(a))return;
 for(auto x:r)printf("%02x",int(x));
 printf(" %d %d\n",type,cost);
}
void sim(int cost){
 Row r=row;
 sort(r.begin(),r.end());
 // Fix the first three, choose entry 4, fix entry 5, permute the last three.
 for(int i=3;i<8;i++){
  Row x=r; rotate(x.begin()+3,x.begin()+i,x.begin()+i+1);
  do{
   B a[64];for(int j=0;j<64;j++)a[j]=x[(j/8)^(j%8)];
   if(mds(a)){emit(x,0,cost);return;}
  }while(next_permutation(x.begin()+5,x.end()));
 }
}
void liu(int cost,int type){
 Row r=row;
 sort(r.begin(),r.end());
 // Representatives under affine index permutations on Z/8Z.
 do {
  bool canonical=true;
  for(int start=0;start<8&&canonical;start++)if(r[start]==r[0]){
   for(int step=1;step<8&&canonical;step+=2){
    for(int j=1;j<8;j++){
     int v=r[(start+step*j)%8];
     if(v!=r[j]){canonical=v>r[j];break;}
    }
   }
  }
  if(canonical)emit(r,type,cost);
 }while(next_permutation(r.begin()+1,r.end()));
}
void select_row(int pos,int start,int left,int sum,int reps,int type,int cost){
 if(had&&pos==7){
  int x=sum^1;
  if(x&&orderOf[x]>=start&&weight[x]==left){row[7]=x;sim(cost);}
  return;
 }
 if(pos==8){if(!left)liu(cost,type);return;}
 for(int i=start;i<=255;i++){
  int v=idx[i],w=weight[v];
  if((8-pos)*w>left)break;
  int run=(pos&&v==row[pos-1])?reps+1:1;
  int t=type;
  if(run==2)t++;
  if(run==3)t=type==1?4:5;
  if(t>4||run>3||(type==3&&run==2))continue;
  row[pos]=v;
  select_row(pos+1,i+had,left-w,sum^v,run,t,cost);
 }
}
int main(int argc,char**argv){
 if(argc!=3)return 2;
 setup(strtol(argv[1],nullptr,16));had=string(argv[2])=="hadamard";
 for(int i=1;i<=255;i++){
  idx[i]=i;
  for(int b=0;b<8;b++)weight[i]+=__builtin_popcount(m[i][1<<b])-1;
 }
 stable_sort(idx+1,idx+256,[](int a,int b){return weight[a]<weight[b];});
 for(int i=1;i<=255;i++)orderOf[idx[i]]=i;
 for(int c=0;c<=8*weight[idx[255]];c++)select_row(0,1,c,0,0,0,c);
}
