// Paar-II explores every pair with maximum overlap, in lexicographic order.
// Budget is the number of visited states (0 requests unrestricted traversal).
// Output a concrete SLP, state count and a flag for exhaustive traversal.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
using U = uint64_t;
using Op = std::pair<int,int>;
std::vector<U> loc;
std::vector<Op> ops, best;
long long visited, budget;
bool truncated = false;
int min_cost=100000;
void dfs(int cost){
    if (budget && visited>=budget) { truncated=true;return; }
    ++visited;
    int high=1;
    std::vector<Op> ties;
    int n=loc.size();
    for(int i=0;i<n;i++){
        if(!loc[i])continue;
        for(int j=i+1;j<n;j++){
            int w=__builtin_popcountll(loc[i]&loc[j]);
            if (w<high || w<2)continue;
            if (w>high){ties.clear();high=w;}
            ties.emplace_back(i,j);
        }
    }
    if(high==1 && cost<min_cost){best=ops;min_cost=cost;}
    for(auto [i,j]:ties){
        U shared=loc[i]&loc[j];
        loc[i]^=shared;loc[j]^=shared;loc.push_back(shared);ops.emplace_back(i,j);
        dfs(cost-high+1);
        loc[i]^=shared;loc[j]^=shared;loc.pop_back();ops.pop_back();
        if (truncated)return;
    }
}
int main(int argc,char **argv){
    budget=std::stoll(argv[1]);
    int count,m,n;
    if(!(std::cin>>count>>m>>n)||m!=n||(n!=16&&n!=32&&n!=64)||count!=1)return 2;
    loc.resize(n);
    int cost=-n;
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        int bit;std::cin>>bit;
        if(bit)loc[j]|=U(1)<<i;
        cost+=bit;
    }
    dfs(cost);
    if(min_cost==100000)return 3;
    std::cout<<"# "<<visited<<" "<<(!truncated)<<" "<<min_cost<<"\n";
    int wire=n;
    for(auto [i,j]:best){
        auto u=loc[i]&loc[j];
        loc[i]^=u;loc[j]^=u;loc.push_back(u);
        std::cout<<"x"<<wire++<<" = x"<<i<<" + x"<<j<<"\n";
    }
    for(int i=0;i<n;i++){
        int a=-1;
        for(int j=0;j<(int)loc.size();j++)if(loc[j]>>i&1){
            if(a<0){a=j;continue;}
            std::cout<<"x"<<wire<<" = x"<<a<<" + x"<<j<<"\n";
            a=wire++;
        }
        std::cout<<"y"<<i<<" = x"<<a<<"\n";
    }
    return wire-n!=min_cost;
}
