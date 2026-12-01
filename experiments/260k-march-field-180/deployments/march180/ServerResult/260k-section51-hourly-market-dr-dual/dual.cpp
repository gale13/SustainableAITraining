#include "../260k-section51-start-time-workload/market.cpp"
#include <unordered_map>

namespace {
constexpr int horizon = 120;
constexpr double joules_per_kwh = 3.6e6, sigma = .24, time_target = 86400. / horizon;
struct Predictions { double m[5][3]; };
std::unordered_map<double, Predictions> mean_cache[3];

const Predictions& epoch_means(double J, int phase) {
    auto [entry, inserted] = mean_cache[phase-1].try_emplace(J);
    if (inserted) for (int a=0; a<5; ++a) means(J,phase,a,entry->second.m[a]);
    return entry->second;
}

struct Order { int action; double fraction; double score; };
// The order is a share of this epoch's load. Under the observed-power forecast,
// expected green kWh vary continuously from zero to min(mean demand, P_last * mean T).
Order decide(const Predictions& forecasts, double clock, double observed,
             double balance, double b, double energy_target, const double* multiplier) {
    Order best{0,0,INFINITY};
    for (int a=0; a<5; ++a) {
        const double* m=forecasts.m[a];
        double t=m[0], d=m[1]/joules_per_kwh;
        double price=price_integral(clock,t)/t + premium;
        double g=0;
        if (multiplier[0]*price/b < 1./energy_target)
            g=std::min({d, std::max(0.,observed)*t/joules_per_kwh, balance/price});
        double score=(d-g)/energy_target + multiplier[0]*price*g/b
            + multiplier[1]*t/time_target + multiplier[2]*(m[2]-sigma*t)/(sigma*time_target);
        if (score < best.score) best={a,g/d,score};
    }
    return best;
}

struct Bill { double green=0, paid=0, grid_only=0; };
Bill settle(double clock,double t,double demand,double alpha,double fraction,double balance) {
    const double stop=clock+t, power=demand/t;
    int i=std::upper_bound(knots.begin(),knots.end(),clock)-knots.begin()-1;
    Bill bill;
    while (clock < stop) {
        int h=static_cast<int>(clock/3600.);
        double end=std::min({stop,knots[i+1],(h+1)*3600.});
        double slope=(pv[i+1]-pv[i])/(knots[i+1]-knots[i]);
        double x=alpha*(pv[i]+slope*(clock-knots[i])), y=alpha*(pv[i]+slope*(end-knots[i]));
        double kwh=capped(x,y,power*fraction,end-clock)/joules_per_kwh;
        double price=rates[h]+premium;
        double payment=std::min(price*std::max(0.,kwh),std::max(0.,balance-bill.paid));
        bill.green+=payment/price;
        bill.paid+=payment;
        bill.grid_only+=rates[h]*power*(end-clock)/joules_per_kwh;
        clock=end;
        if (clock>=knots[i+1]) ++i;
    }
    return bill;
}
}

extern "C" void dual_run(double start,double alpha,double reference_kwh,double budget,
                         const unsigned char* donors,double* totals,double* trace) {
    invalid_window=false;
    const double b=budget/horizon, energy_target=reference_kwh/horizon, step=1./std::sqrt(horizon);
    double clock=start, paid=0, J=initial_J, mu[3]={};
    int phase=1;
    std::fill(totals,totals+16,0.);
    for (int r=0; r<horizon; ++r) {
        int e=r%4;
        if (!e) { J=initial_J; phase=1; }
        double obs[3];
        latest_observation(clock,alpha,obs);
        if (invalid_window) return;
        const Predictions& forecasts=epoch_means(J,phase);
        double balance=std::max(0.,budget-paid);
        Order order=decide(forecasts,clock,obs[0],balance,b,energy_target,mu);
        int a=order.action, donor=donors[r];
        const double* m=forecasts.m[a];
        double retention=m[2]/(m[0]*J);
        double t=m[0]*tr[a][e][donor], d=m[1]*dr[a][e][donor];
        double next_J=J*std::clamp(retention+vr[a][e][donor]+retention_shift(retention,a,e),1e-12,1.);
        if (!std::isfinite(t) || !std::isfinite(order.score)) {invalid_window=true;return;}
        if (clock+t>start+86400.) return;
        Bill bill=settle(clock,t,d,alpha,order.fraction,balance);
        double cost=bill.grid_only+premium*bill.green, eps=t*next_J;
        double shortfall=std::max(0.,d-renewable(clock,t,alpha));
        if (trace) {
            double row[]={clock,(double)phase,J,(double)ACTIONS[a],(double)donor,obs[0],obs[1],
                          m[0],m[1],m[2],mu[0],mu[1],mu[2],balance,order.fraction,
                          order.score,t,d,next_J,bill.green,bill.paid,cost,bill.grid_only};
            std::copy(row,row+23,trace+r*23);
        }
        mu[0]=std::max(0.,mu[0]+step*(bill.paid/b-1.));
        mu[1]=std::max(0.,mu[1]+step*(t/time_target-1.));
        mu[2]=std::max(0.,mu[2]+step*(eps-sigma*t)/(sigma*time_target));
        paid+=bill.paid;
        totals[0]++; totals[1]+=cost; totals[2]+=t; totals[3]+=d/joules_per_kwh;
        totals[4]+=bill.green; totals[5]=paid; totals[6]+=eps; totals[7]+=bill.grid_only;
        totals[8]+=shortfall; if(e==3) totals[9]+=next_J;
        totals[10+a]++; totals[15]=std::max(totals[15],paid-budget);
        phase=next_phase(phase,J,next_J); J=next_J; clock+=t;
    }
}
