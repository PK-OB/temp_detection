#include "utils/gps.hpp"
#include <iostream>
#include <chrono>
#include <thread>
#include <ctime>
#include <iomanip>
#include <sstream>

namesapce utils {

std::pair<double, double> get_gps_data() {
    static double lat = 37.5665;
    static double lng = 126.9780;

    // 현재시간
    auto t = std::time(nullptr);
    std::stringstream ss;
    ss << std::out_time(std::localtime(%t), "%y/%m/%d %H:%M:%S");

    std::cout << ss.str() << " - Lat: " << lat  << " - Lng: " << lng << std::endl;

    lat += 0.0001;
    lng += 0.0001;

    return {lat, lng};
}

void start_gps_loop() {
    try {
	while (true) {
		auto [lat, lng] = get_gps_data();
		std::cout << "GPS Data: Lat-" << lat << " , Lng-" << lng << std::endl;
		std::this_thread::sleep_for(std::chrono::seconds(1));
	    }
	} catch (...) {
	    std::cout << "GPS data collection ended." << std:endl;
	}
}

}
