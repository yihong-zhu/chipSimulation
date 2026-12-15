#pragma once
#include <fstream>
#include <cstdio>
#include <iostream>
#include <string>
#include <Eigen/Dense>
#include "params.h"
#include "hrom.h"

inline void saveSnapshot(const double* u, size_t count, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n"; 
        return; 
    }
    file.write(reinterpret_cast<const char*>(u), count * sizeof(double));
}

inline void loadSnapshot(double* u, size_t count, const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n"; 
        return; 
    }
    file.read(reinterpret_cast<char*>(u), count * sizeof(double));
}

inline Eigen::MatrixXd buildSnapshotMatrix(const std::string& timesFile) {
    size_t size = nx * ny;               // full grid incl. ghost cells
    size_t N = (nx - 2) * (ny - 2);      // interior cells = ROM dofs
    Eigen::VectorXd u(size);         // one snapshot

    std::ifstream times(timesFile);
    std::size_t line_count = 0;
    std::string line;
    while (std::getline(times, line)) { line_count++; }
    times.clear(); // clear end of file flag
    times.seekg(0); // rewind to the beginning of the file

    Eigen::MatrixXd S(N, line_count); // snapshot matrix (N x ns)

    // Load the snapshots
    int step;
    double t;
    int n = 0;
    while(times >> step >> t){
        char filename[64];
        std::snprintf(filename, sizeof(filename), "data/FOM/snapshot_%07d.bin", step);
        loadSnapshot(u.data(), size, filename);
        
        Eigen::Map<Eigen::MatrixXd> grid(u.data(), nx, ny);
        S.col(n) = grid.block(1, 1, nx-2, ny-2).reshaped();
        n++;
    }
    std::cout << "loaded " << n << " snapshots, N = " << N << "\n";

    return S;
}

inline void saveReducedMesh(ReducedMesh& rm, Eigen::VectorXd& xi, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file){
        std::cerr << "cannot open " << filename << "\n";
        return;
    }
    int n1Mesh = rm.sampledCells_neighbors.size();
    Eigen::VectorXd xi_s = xi(rm.sampledCells); // ECSW weights on the sampled cells

    file.write(reinterpret_cast<const char*>(&rm.nSample), sizeof(int));
    file.write(reinterpret_cast<const char*>(&n1Mesh), sizeof(int));
    file.write(reinterpret_cast<const char*>(rm.sampledCells_neighbors.data()), n1Mesh * sizeof(int)); // level 1 reduced mesh
    file.write(reinterpret_cast<const char*>(xi_s.data()), xi_s.size() * sizeof(double)); // ECSW weights
}