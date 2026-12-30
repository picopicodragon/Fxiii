// Price-only offline replay. Binary protocol v2, little endian, IEEE doubles.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;

namespace {
constexpr int total=466560, modes=3, paths=27;
constexpr double fee=2.0, initial=1000000.;
void check(bool ok) { if (!ok) throw runtime_error("invalid price replay"); }
template<class T> T read_value(istream& in) {
    T v{};
    check(bool(in.read(reinterpret_cast<char*>(&v),sizeof(v))));
    return v;
}
using Byte=uint8_t;
struct Bar { double o,h,l,c; };
struct Path { double bp=0; int gap=0; };
struct Quote {
    int a,b;
    double price,lot,stop,slow,atr;
    uint64_t present=0;
    vector<Bar> bars;
    bool has(int i) const {return (present>>i)&1;}
    // Cache only identical entry, side, stop, target and deadline on this hour.
    array<vector<Path>,12> cache;
    const Path* moves(int stop_index,int action) {
        auto& group=cache[4*stop_index+action];
        if (!group.empty()) return group.data();
        group.resize(paths);
        int side=(action&1)?-1:1;
        for (int delay=0;delay<3;delay++) {
            int offset=array<int,3>{1,6,12}[delay]+(action>=2?5:0);
            for (int target=0;target<3;target++) {
                int deadline=0;
                Path result;
                if (!has(offset)) result.gap=present?2:1;
                else {
                    double entry=bars[offset].o;
                    double loss=entry-side*(stop_index+1)*atr;
                    double gain=entry+side*array<double,3>{1.5,3.,5.}[target]*atr;
                    for (int i=offset;i<=50;i++) {
                        if (!has(i)) {result.gap=3;break;}
                        auto& r=bars[i];
                        double close=r.c;
                        bool done=true;
                        if (side==1?r.l<=loss:r.h>=loss)
                            close=side==1?min(loss,r.o):max(loss,r.o);
                        else if (side==1?r.h>=gain:r.l<=gain) close=gain;
                        else done=false;
                        result.bp=10000*side*(close-entry)/price;
                        if (done) break;
                        if (i==20 || i==30)
                            group[delay*9+deadline++*3+target]=result;
                    }
                }
                for (;deadline<3;deadline++) group[delay*9+deadline*3+target]=result;
            }
        }
        return group.data();
    }
};
struct Hour {int day,session; vector<Quote> quotes;};
struct Leg {int a,b;double lot,risk,quality;const Path* moves;};
struct Result {
    double net=0,stress=0,dd=0,leverage=0,lots=0,observed=0;
    uint32_t filled=0,empty=0,entry=0,exit_gap=0;
};
static_assert(sizeof(Result)==64 && sizeof(Bar)==32);
struct Account {
    double equity=initial,peak=initial,opening=initial,extra=0;
    int day=-1;
    Result r;
    void step(int today,const vector<Leg>& orders,int mode,int path) {
        if (today!=day) { day=today; opening=equity; }
        double daily=equity-opening*.98,dd=equity-peak*.92;
        double gross=0,margin=0,risk=0,pnl=0;
        double used[32]={};
        int positions=0;
        for (auto& leg:orders) {
            if (positions==3 || min(daily,dd)<=risk) break;
            double weight=mode==2?leg.quality*(equity<peak*.96?.5:1.):1.;
            double target=mode==0?.01:equity*.0025*weight/leg.risk;
            if (mode==2) target=min(target,equity*.75*weight/leg.lot);
            double limit=min({target,1.,equity*.0025/leg.risk,
                (min(equity*.005,min(daily,dd))-risk)/leg.risk,
                (equity*1.5-gross)/leg.lot,(equity*.20-margin)/(leg.lot*.10),
                (equity*.75-used[leg.a])/leg.lot,(equity*.75-used[leg.b])/leg.lot});
            if (limit<.01) continue;
            double lots=(1+floor((limit-.01)/.01+1e-10))/100.;
            if (lots>limit+1e-10) continue;
            double value=lots*leg.lot,loss=lots*leg.risk;
            positions++;
            used[leg.a]+=value; used[leg.b]+=value;
            gross+=value; margin+=value*.10; risk+=loss;
            r.leverage=max(r.leverage,gross/equity);
            const Path& move=leg.moves[path];
            extra+=value*2*fee/10000;
            if (move.gap) {
                if (move.gap==1) r.empty++;
                else if (move.gap==2) r.entry++;
                else r.exit_gap++;
                pnl-=loss; // Match the legacy sensitivity, never mark as an actual fill.
            } else {
                double change=value*(move.bp-fee)/10000;
                r.filled++; r.lots+=lots; r.observed+=change; pnl+=change;
            }
        }
        equity+=pnl; peak=max(peak,equity);
        r.dd=max(r.dd,1-equity/peak);
    }
    Result finish() {
        r.net=equity-initial; r.stress=r.net-extra;
        return r;
    }
};

vector<Hour> hours(istream& in) {
    int n=read_value<uint16_t>(in);
    check(n>0 && n<=750);
    vector<Hour> data(n);
    for (auto& h:data) {
        h.day=read_value<uint32_t>(in);
        h.session=read_value<Byte>(in);
        check(h.session<3);
        h.quotes.resize(read_value<Byte>(in));
        for (auto& q:h.quotes) {
            q.a=read_value<Byte>(in); q.b=read_value<Byte>(in);
            q.price=read_value<double>(in); q.lot=read_value<double>(in);
            q.stop=read_value<double>(in); q.slow=read_value<double>(in);
            q.atr=read_value<double>(in);
            check(q.a<32 && q.b<32 && q.a!=q.b && q.lot>0 && q.stop>0 && q.price>0 && q.atr>0);
            q.present=read_value<uint64_t>(in);
            check(!(q.present>>60));
            q.bars.resize(51);
            for (int i=0;i<=50;i++) if (q.has(i)) q.bars[i]=read_value<Bar>(in);
        }
    }
    return data;
}

void solve(istream& in,ostream& out) {
    check(read_value<uint32_t>(in)==0x46584732);
    auto data=hours(in);
    vector<Result> results(total);
    vector<bool> assigned(total);
    int groups=read_value<uint16_t>(in);
    check(groups>0 && groups<=1440);
    for (int g=0;g<groups;g++) {
        int stop=read_value<Byte>(in);
        check(stop<3);
        int count=read_value<uint16_t>(in);
        check(count>0 && count<=480);
        vector<int> bases(count);
        for (auto& base:bases) {
            auto id=read_value<uint32_t>(in);
            check(id<total && id%243==unsigned(stop*81));
            base=int(id);
        }
        Account books[4][modes][paths];
        int n=read_value<uint16_t>(in),prev=-1;
        check(n<=int(data.size()));
        for (int j=0;j<n;j++) {
            int index=read_value<uint16_t>(in);
            check(index>prev && index<int(data.size()));
            prev=index;
            Hour& hour=data[index];
            vector<Leg> orders;
            int len=read_value<Byte>(in);
            for (int k=0;k<len;k++) {
                int code=read_value<Byte>(in);
                check(code/4<int(hour.quotes.size()));
                auto& q=hour.quotes[code/4];
                double width=q.stop*(stop+1)/2;
                orders.push_back({q.a,q.b,q.lot,q.lot*(width+fee)/10000,
                    clamp(abs(q.slow)/width,.25,1.),q.moves(stop,code%4)});
            }
            // Empty hours cannot change equity or the first opening balance of a day.
            for (int session:{0,hour.session+1})
                for (int mode=0;mode<modes;mode++)
                    for (int p=0;p<paths;p++)
                        books[session][mode][p].step(hour.day,orders,mode,p);
        }
        for (int base:bases) for (int s=0;s<4;s++)
            for (int mode=0;mode<modes;mode++) for (int p=0;p<paths;p++) {
                int id=base+s*58320+mode*paths+p;
                check(id<total && !assigned[id]);
                assigned[id]=true;
                results[id]=books[s][mode][p].finish();
            }
    }
    check(in.peek()==EOF && all_of(assigned.begin(),assigned.end(),[](bool x){return x;}));
    check(bool(out.write(reinterpret_cast<char*>(results.data()),sizeof(Result)*total)));
}
}
int main(int argc,char** argv) {
    try {
        check(argc==3);
        ifstream input(argv[1],ios::binary);
        ofstream output(argv[2],ios::binary);
        solve(input,output);
        output.close();
        check(bool(output));
    } catch (const exception& e) {cerr<<e.what()<<'\n';return 1;}
}
