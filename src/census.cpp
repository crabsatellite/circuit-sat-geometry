// A complete finite graph audit. No ordering constraints or pruning of dead gates.
// c++ -O3 -std=c++17 census.cpp -o census && ./census
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>
using namespace std;
using Bits=uint32_t;
using Id=uint64_t;
struct Gate{int a,b,f;};
struct Vertex{Id id; bool padded; unsigned long long root;};
void require(bool b){if(!b)throw runtime_error("check failed");}
struct Graph{
 int k,g,target,mask;
 array<Bits,10> val{};
 array<Gate,6> gates{};
 vector<Vertex> vv;
 vector<int> parent,sz;
 unordered_map<Id,int> index;
 uint64_t tried=0;
 // Pack each gate in 10 bits. Three bits per input pin, four function bits.
 static int code(Gate t){return t.a+(t.b<<3)+(t.f<<6);}
 Bits eval(Bits a,Bits b,int m){
  Bits r=0;
  if(m&1)r|=~a&~b;
  if(m&2)r|=~a&b;
  if(m&4)r|=a&~b;
  if(m&8)r|=a&b;
  return r&mask;
 }
 int top(int x){
  while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}
  return x;
 }
 void link(int x,int y){
  x=top(x);y=top(y);if(x==y)return;
  if(sz[x]<sz[y])swap(x,y);
  parent[y]=x;sz[x]+=sz[y];
 }
 void accept(Id id){
  int live=1<<(k+g-1);
  for(int h=g-1;h>=0;--h)if((live>>(k+h))&1)
    live|=(1<<gates[h].a)|(1<<gates[h].b);
  auto t=gates[g-1];
  uint64_t root=(uint64_t(t.f)<<32)|(uint64_t(val[t.a])<<16)|val[t.b];
  vv.push_back({id,__builtin_popcount(live>>k)==k-1,root});
 }
 void gen(int h,Id id){
  int j=k+h;
  for(int a=0;a<j;a++)for(int b=0;b<j;b++){
   Bits x=val[a],y=val[b];
   if(h+1==g){
    // A last-gate truth-table entry must be constant on each pin fibre.
    // Sum 16 for every pin pair, including all rejected assignments.
    tried+=16;
    Bits bins[]={~x&~y&Bits(mask),~x&y,x&~y,x&y};
    int ones=0,free=0;bool bad=false;
    for(int z=0;z<4;z++){
     auto part=bins[z]&target;
     if(!bins[z])free|=1<<z;
     else if(part==bins[z])ones|=1<<z;
     else if(part){bad=true;break;}
    }
    if(bad)continue;
    for(int t=free;;t=(t-1)&free){
     gates[h]={a,b,ones|t};
     require(eval(x,y,ones|t)==Bits(target));
     accept(id|(Id(code(gates[h]))<<(h*10)));
     if(!t)break;
    }
   }else for(int f=0;f<16;f++){
    val[j]=eval(x,y,f);gates[h]={a,b,f};
    gen(h+1,id|(Id(code(gates[h]))<<(h*10)));
   }
  }
 }
 void run(int n,int budget,bool parity){
  k=n;g=k-1+budget;mask=(1<<(1<<k))-1;target=parity?0:mask;
  for(int i=0;i<k;i++){
   for(int z=0;z<(1<<k);z++)if((z>>i)&1)val[i]|=1u<<z;
   if(parity)target^=val[i];else target&=val[i];
  }
  gen(0,0);
  uint64_t total=1;for(int p=k;p<k+g;p++)total*=16*p*p;
  require(tried==total);
  int nverts=vv.size();index.reserve(nverts);
  for(int i=0;i<nverts;i++){
   auto x=vv[i].id;require(index.emplace(x,i).second);
   parent.push_back(i);sz.push_back(1);
   auto edge=[&](Id y){auto j=index.find(y);if(j!=index.end())link(i,j->second);};
   for(int j=0;j<g;j++){
    for(int p:{10*j,10*j+3})for(int b=0;b<k+j;b++)
     if(((x>>p)&7)!=Id(b))edge((x&~(Id(7)<<p))|(Id(b)<<p));
    for(int l=6;l<10;l++)edge(x^(Id(1)<<(10*j+l)));
   }
  }
  int mx=0,cc=0,pc=0,pend=0,isol=0;
  map<int,int> pad;
  map<int,uint64_t> labels;
  for(int i=0;i<nverts;i++){
   if(top(i)==i){cc++;mx=max(mx,sz[i]);isol+=sz[i]==1;}
   if(vv[i].padded){pad[top(i)]++;labels[top(i)]=vv[i].root;pend++;}
  }
  if(parity&&budget<=2)for(int i=0;i<nverts;i++)if(pad.count(top(i)))
    require(labels[top(i)]==vv[i].root);
  pc=pad.size();
  cout<<(parity?"xor":"and")<<','<<n<<','<<g<<','<<tried<<','<<nverts<<','<<cc<<','<<isol<<','<<mx<<','<<pend<<','<<pc<<endl;
  if(parity){
   int expected=1;
   if(budget==0){expected=1<<(k-2);for(int i=2;i<=k;i++)expected*=i*(i-1);}
   if(budget==1){expected=2<<(k-2);for(int i=2;i<=k;i++)expected*=2*i-3;}
   if(budget==2)expected=k==2?2:4*((1<<k)-2-k);
   require(pc==expected);
  }
 }
};
int main(){
 cout<<"target,k,g,encodings,valid,components,isolated,largest,padded,padded_components"<<endl;
 for(int k=2;k<=4;k++)for(int d=0;d<=2&&k+d<=5;d++){
   Graph().run(k,d,true);
   if(k<=3&&k+d<=4)Graph().run(k,d,false);
 }
}
