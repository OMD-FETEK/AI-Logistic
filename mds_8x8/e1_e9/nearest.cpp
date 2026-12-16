#include <cmath>
#include <algorithm>
#include <vector>
// query and train arrays column-major. Lower values count as more atypical.
extern "C" void nearest(const double* x,const double* y,int n,int m,int p,int k,int signed_distance,double* out){
 std::vector<double> d(n);
 for(int i=0;i<m;i++){
  std::fill(d.begin(),d.end(),0.);
  for(int j=0;j<p;j++){
   double q=y[j*m+i];
   for(int a=0;a<n;a++)d[a]+=(signed_distance ? std::max(0.,x[j*n+a]-q) : std::abs(x[j*n+a]-q));
  }
  std::nth_element(d.begin(),d.begin()+k-1,d.end());
  out[i]=d[k-1];
 }
}
