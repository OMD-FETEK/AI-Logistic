#include <iostream>
#include <string>
int main(int argc,char **argv){
    int poly=std::stoi(argv[1],nullptr,16);
    int bits=poly<256?4:8;
    int w[256]={};
    for (int i=0;i<(1<<bits);i++){
        int v=i;
        for(int b=0;b<bits;b++){
            w[i]+=__builtin_popcount(v);
            v=2*v^((v&(1<<(bits-1)))?poly:0);
        }
    }
    std::string s;
    std::cout<<"W\n";
    while(std::cin>>s){
        int n=0;
        for(int i=0;i<int(s.size());i+=2)n+=w[std::stoi(s.substr(i,2),nullptr,16)];
        std::cout<<n<<"\n";
    }
}
