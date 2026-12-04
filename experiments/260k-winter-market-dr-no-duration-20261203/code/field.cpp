// Use the exact decision and settlement functions from the five-policy experiment.
#include "../260k-section51-hourly-market-dr-dual/dual.cpp"

extern "C" int field_order(const double *means_in, double clock, double observed,
                           double balance, double budget_unit, double energy_unit,
                           double quality_time_scale_s, const double *mu, double *fraction) {
    Predictions forecasts;
    for (int a=0; a<5; ++a)
        std::copy_n(means_in+3*a, 3, forecasts.m[a]);
    // The shared scorer takes (budget, time, DWAE). Zero removes the time term.
    double prices[] = {mu[0], 0., mu[1]*time_target/quality_time_scale_s};
    Order order = decide(forecasts, clock, observed, balance, budget_unit, energy_unit, prices);
    *fraction = order.fraction;
    return order.action;
}

extern "C" void field_dr_bill(double clock, double seconds, double joules,
                              double fraction, double balance, double *out) {
    Bill bill = settle(clock,seconds,joules,1.,fraction,balance);
    out[0] = bill.grid_only + premium*bill.green;
    out[1] = bill.green;
    out[2] = bill.paid;
}
