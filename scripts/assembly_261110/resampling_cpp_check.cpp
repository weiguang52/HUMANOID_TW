#include "leg_yaw_interpolation.hpp"
#include "leg_yaw_constraints.hpp"
#include <iostream>
#include <iomanip>
int main(){double t;std::cout<<std::setprecision(17);while(std::cin>>t){tw::Vec a(28),b(28);for(int i=0;i<28;++i)std::cin>>a[i];for(int i=0;i<28;++i)std::cin>>b[i];const auto q=tw::interpolate_leg_yaw(a,b,t);std::cout<<tw::named_leg_yaw_valid(q);for(int i=0;i<28;++i)std::cout<<" "<<q[i];std::cout<<"\n";}}
