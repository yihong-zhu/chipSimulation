#pragma once
#include <fstream>
#include <iostream>
#include <string>

inline void saveSnapshot(const double* u, size_t count, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n"; 
        return; 
    }
    file.write(reinterpret_cast<const char*>(u), count * sizeof(double));
}