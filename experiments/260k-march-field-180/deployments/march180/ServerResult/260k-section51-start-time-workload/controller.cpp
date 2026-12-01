// Pure decision function. Its inputs contain no noise bank, donor IDs, clock,
// future PV trajectory, or environmental scenario interface.
#include <algorithm>
#include <limits>

extern "C" int choose_action(const double* means, double V, double weight,
                              double Q, double sigma, double observed_power,
                              double* estimated_shortfall, double* scores) {
    int chosen=0;
    double best=std::numeric_limits<double>::infinity();
    for(int a=0;a<5;a++) {
        const double T=means[3*a], D=means[3*a+1], epsilon=means[3*a+2];
        estimated_shortfall[a]=std::max(0.,D-observed_power*T);
        scores[a]=(V*estimated_shortfall[a]+weight*Q*(epsilon-sigma*T))/T;
        if(scores[a]<best) { best=scores[a]; chosen=a; }
    }
    return chosen;
}

// Cost controllers see only MLP means, published tariffs and the last observed
// PV power. The environment, noise library and future PV are not arguments.
// mode 0: drift-plus-cost / mean duration (cost rate).
// mode 1: drift-plus-cost per decision (fixed-workload total-cost surrogate).
extern "C" int choose_cost_action(const double* means, const double* average_tariffs,
        double observed_power, double local_lcoe, double reference_price,
        double V, double weight, double Q, double sigma, int mode,
        double* estimated_cost, double* scores) {
    int chosen=0;
    double best=std::numeric_limits<double>::infinity();
    for(int a=0;a<5;a++) {
        const double T=means[3*a], D=means[3*a+1], eps=means[3*a+2];
        const double green=std::min(D,std::max(0.,observed_power)*T);
        estimated_cost[a]=((D-green)*average_tariffs[a]+green*local_lcoe)/3.6e6;
        // Fixed, declared unit conversion using the existing flat-grid tariff;
        // no V tuning is performed. At flat tariff and zero PV, this is D.
        const double equivalent_energy=estimated_cost[a]*3.6e6/reference_price;
        scores[a]=V*equivalent_energy+weight*Q*(eps-sigma*T);
        if(mode==0)scores[a]/=T;
        if(scores[a]<best){best=scores[a];chosen=a;}
    }
    return chosen;
}
