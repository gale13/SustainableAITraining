// New Section 5.1 accounting and GreenWare-inspired batch adaptation.
// Frozen model/noise dynamics, with a continuous real-calendar PV horizon.
#include "engine.cpp"
static std::vector<double> rates;
static double premium, local_lcoe;
static double start_time=0.,deadline=86400.;
extern "C" void set_window(double start,double stop){start_time=start;deadline=stop;}
static double contract_share, ppa_delivered;
static double reference_price;
extern "C" int choose_cost_action(const double*,const double*,double,double,double,
    double,double,double,double,int,double*,double*);
extern "C" void set_cost_reference_price(double price){reference_price=price;}
extern "C" void set_contract_share(double share){contract_share=share;}
extern "C" void set_ppa_price(double price){ppa_delivered=price;}
extern "C" void set_prices(const double* hourly,double green_premium,double lcoe){
    rates.assign(hourly,hourly+24);premium=green_premium;local_lcoe=lcoe;
}
extern "C" void set_hourly_prices(const double* hourly,int n,double green_premium,double lcoe){
    rates.assign(hourly,hourly+n);premium=green_premium;local_lcoe=lcoe;
}
static double price_integral(double start,double duration){
    double stop=start+duration,total=0;
    if(start<0 || stop>rates.size()*3600.)return std::numeric_limits<double>::infinity();
    while(start<stop){int h=(int)(start/3600);double b=std::min(stop,(h+1)*3600.);
        total+=(b-start)*rates[h];start=b;}
    return total;
}
// Integral of min(cap, linear PV), including the exact crossing.
static double capped(double x,double y,double cap,double dt){
    if(std::max(x,y)<=cap)return (x+y)*.5*dt;
    if(std::min(x,y)>=cap)return cap*dt;
    double f=(cap-x)/(y-x);
    return x<cap ? dt*((x+cap)*.5*f+cap*(1-f)) : dt*(cap*f+(cap+y)*.5*(1-f));
}
// policy 0 Grid; 1 Market; 2 Market+DR; 3 original TARS LYA;
// 4 co-location cost-rate LYA; 5 co-location per-decision total-cost surrogate.
// Epoch-average demand power is an explicit approximation, not measured fine-scale load.
extern "C" void account(int policy,double start,double duration,double demand,double alpha,double rho,double* out){
    std::fill(out,out+5,0.);
    if(start<0 || knots.empty() || start+duration>knots.back() || start+duration>rates.size()*3600. || duration<=0){invalid_window=true;out[0]=NAN;return;}
    if(policy==1){
        // Annual contract matching allocated uniformly to epochs. This is an
        // attribute/settlement allocation, not contemporaneous PV delivery.
        double base=demand/duration*price_integral(start,duration)/3.6e6;
        out[1]=contract_share*demand;out[2]=demand;out[3]=base;
        out[0]=(1-contract_share)*base+ppa_delivered*out[1]/3.6e6;out[4]=contract_share*base;
        return;
    }
    double power=demand/duration,stop=start+duration;
    int i=(int)(std::upper_bound(knots.begin(),knots.end(),start)-knots.begin())-1;
    while(start<stop){
        int h=(int)(start/3600);
        double end=std::min({stop,knots[i+1],(h+1)*3600.});
        double slope=(pv[i+1]-pv[i])/(knots[i+1]-knots[i]);
        double x=alpha*(pv[i]+slope*(start-knots[i]));
        double y=alpha*(pv[i]+slope*(end-knots[i]));
        double d=power*(end-start),g=policy==0?0:capped(x,y,rho*power,end-start);
        double base=d*rates[h]/3.6e6;
        out[0]+= policy>=3 ? base-g*rates[h]/3.6e6+g*local_lcoe/3.6e6 : base+g*premium/3.6e6;
        out[1]+=g;out[2]+=policy>=3?d-g:d;out[3]+=base;out[4]+=g*rates[h]/3.6e6;
        start=end;if(start>=knots[i+1])++i;
    }
}
// The following controller helpers consume ONLY means, public prices, past
// outcomes, observed power and a frozen budget. No donor bank or future PV query.
static void fixed_tail(double J,int phase,int first_epoch,int last_epoch,double* out){
    out[0]=out[1]=0;
    for(int e=first_epoch;e<last_epoch;e++){
        double m[3];means(J,phase,2,m);double jp=m[2]/m[0];
        out[0]+=m[0];out[1]+=m[2];phase=next_phase(phase,J,jp);J=jp;
    }
}
struct Candidate {double rho=0,cost=0,finish=0,dwae=0,ratio=-1;bool guard=false,afford=false;};
static Candidate candidate(double J,int phase,int a,int epoch,int tasks,double time,double eps_total,
                           double observed,double quota,const double* m,const double* fresh){
    Candidate c;double jp=m[2]/m[0],tail[2];
    fixed_tail(jp,next_phase(phase,J,jp),epoch%4+1,4,tail);
    int remaining_tasks=tasks-epoch/4-1;
    c.finish=time+m[0]+tail[0]+remaining_tasks*fresh[0];
    // Learning quality uses elapsed training duration, never clock hour.
    c.dwae=(eps_total+m[2]+tail[1]+remaining_tasks*fresh[1])/(c.finish-start_time);
    c.guard=c.finish<=deadline && c.dwae<=.24+1e-12;
    double base=m[1]/m[0]*price_integral(time,m[0])/3.6e6;
    c.afford=base<=quota+1e-12;
    double g=std::min(m[1],std::max(0.,observed)*m[0]);
    if(c.afford)g=std::min(g,std::max(0.,quota-base)*3.6e6/premium);else g=0;
    c.rho=g/m[1];c.cost=base+g*premium/3.6e6;c.ratio=c.rho;return c;
}
extern "C" void market_run(int tasks,int policy,double alpha,const unsigned char* donors,
                            double budget,const double* reference_costs,double* trace){
    invalid_window=false;
    double time=start_time,Q=0,J=initial_J,eps_total=0,spent=0,fresh[2];int phase=1;
    fixed_tail(initial_J,1,0,4,fresh);
    double ref_remaining=0;for(int e=0;e<tasks*4;e++)ref_remaining+=reference_costs[e];
    const double ws[3]={100,10,1};
    for(int epoch=0;epoch<tasks*4;epoch++){
        int e=epoch%4;if(e==0){J=initial_J;phase=1;}
        double observed[3];latest_observation(time,alpha,observed);
        double m[5][3],estimated_es[5],scores[5];
        for(int a=0;a<5;a++){means(J,phase,a,m[a]);estimated_es[a]=std::max(0.,m[a][1]-observed[0]*m[a][0]);}
        int chosen=2;double rho=policy==0?0:(policy==1?contract_share:1),theta=0,remaining=budget-spent;
        double quota=ref_remaining>0?std::max(0.,remaining)*reference_costs[epoch]/ref_remaining:0;
        double borrowed=0,fallback=0,pred_dwae=0,pred_finish=0,pred_cost=0,affordable=1;
        if(policy==3){chosen=choose_action(m[0],.1,ws[phase-1],Q,.24,observed[0],estimated_es,scores);theta=scores[chosen];}
        if(policy==4 || policy==5){
            double average_tariffs[5],estimated_cost[5];
            for(int a=0;a<5;a++)average_tariffs[a]=price_integral(time,m[a][0])/m[a][0];
            chosen=choose_cost_action(m[0],average_tariffs,observed[0],local_lcoe,
                reference_price,.1,ws[phase-1],Q,.24,policy-4,estimated_cost,scores);
            theta=scores[chosen];pred_cost=estimated_cost[chosen];
        }
        if(policy==2){
            Candidate cs[5];bool found=false;
            // First use the proportional allocation. If none is feasible,
            // borrow from the remaining total budget, WITHOUT increasing it.
            for(int pass=0;pass<2 && !found;pass++){
                double allocation=pass==0?quota:std::max(0.,remaining);
                for(int a=0;a<5;a++){
                    cs[a]=candidate(J,phase,a,epoch,tasks,time,eps_total,observed[0],allocation,m[a],fresh);
                    if(!cs[a].guard || !cs[a].afford)continue;
                    if(!found || cs[a].ratio>cs[chosen].ratio+1e-12 ||
                       (std::abs(cs[a].ratio-cs[chosen].ratio)<=1e-12 &&
                       (cs[a].cost<cs[chosen].cost-1e-12 ||
                        (std::abs(cs[a].cost-cs[chosen].cost)<=1e-12 && m[a][0]<m[chosen][0])))){
                        chosen=a;found=true;
                    }
                }
                if(found)borrowed=pass;
            }
            if(!found){
                // Complete all work even if the heuristic cannot satisfy a
                // constraint. Prefer a quality-feasible minimum-cost action;
                // otherwise minimize the normalized constraint violation.
                fallback=1;double best=INFINITY;
                for(int a=0;a<5;a++){
                    cs[a]=candidate(J,phase,a,epoch,tasks,time,eps_total,observed[0],0,m[a],fresh);
                    double violation=std::max(0.,cs[a].dwae/.24-1)+std::max(0.,(cs[a].finish-start_time)/(deadline-start_time)-1);
                    double score=violation*1e6+cs[a].cost;
                    if(score<best){best=score;chosen=a;}
                }
            }
            rho=cs[chosen].rho;pred_dwae=cs[chosen].dwae;pred_finish=cs[chosen].finish;
            pred_cost=cs[chosen].cost;affordable=cs[chosen].afford;
        }
        int donor=(int)donors[epoch];double mt=m[chosen][0],md=m[chosen][1],mh=m[chosen][2];
        double shift=retention_shift(mh/(mt*J),chosen,e);
        double t=mt*tr[chosen][e][donor],d=md*dr[chosen][e][donor];
        double jp=J*std::clamp(mh/(mt*J)+vr[chosen][e][donor]+shift,1e-12,1.);
        // Explicit completion window; PV continues through consecutive real days.
        // Never extrapolate, wrap a day, or compare a partial bill as completed work.
        if(!std::isfinite(t) || time+t>deadline){invalid_window=true;return;}
        double ren=renewable(time,t,alpha),es=std::max(0.,d-ren),eps=t*jp;
        double nq=std::max(0.,Q+eps-.24*t);int np=next_phase(phase,J,jp);
        double bills[5];account(policy,time,t,d,alpha,rho,bills);spent+=bills[0];
        double row[42]={(double)(epoch+1),(double)(epoch/4+1),(double)(e+1),time,(double)phase,(double)np,
            (double)ACTIONS[chosen],(double)(donor+1),J,jp,t,d,ren,es,eps,Q,nq,ws[phase-1],mt,md,mh,
            estimated_es[chosen],theta,(double)(policy>=3),observed[0],observed[1],observed[2],observed[0]*mt,
            rho,bills[0],bills[1],bills[2],bills[3],quota,remaining,borrowed,fallback,pred_dwae,
            (policy==2 ? (pred_finish-start_time)/3600 : 0),pred_cost,spent,affordable};
        std::copy(row,row+42,trace+epoch*42);
        J=jp;phase=np;Q=nq;time+=t;eps_total+=eps;ref_remaining-=reference_costs[epoch];
    }
}
