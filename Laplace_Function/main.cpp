#include <iostream>
#include <vector>
#include <string>

#include "ParseMATFile.h"
#include "ConstructeLaplaceMtx.h"

using namespace std;

// 模板函数：用于分配任意类型的二维数组
template <typename T>
T** allocate2D(long int nx, long int ny) {
    T** tab = new T*[nx];
    for (long int i = 0; i < nx; i++) {
        tab[i] = new T[ny]();
    }
    return tab;
}

// 模板函数：用于释放二维数组
template <typename T>
T** free2D(T** tab, long int nx) {
    if (tab != nullptr) {
        for (long int i = 0; i < nx; i++) {
            delete[] tab[i];
        }
        delete[] tab;
    }
    return nullptr;
}

int main()
{
    cout << "Hello world ..." << endl;
    
    ParseMATFile matio;
    ConstructeLaplaceMtx laplace;
    
    const string filename = "";
    const string coo_mtx_filename = "";
    
    long int nnz = 0, dim = 0;
    int size[3] = { 0 };

    vector<long int> mtx_rows;
    vector<long int> mtx_cols;
    vector<float> mtx_val;

    cout << "Reading ..." << endl;
    
    int* val = matio.GetMATData_Int(filename.c_str(), "size", nnz, dim);
    if (val != nullptr) {
        size[0] = val[0];
        size[1] = val[1];
        size[2] = val[2];
    }

    double* data = matio.GetMATData_Double(filename.c_str(), "surf_idx", nnz, dim);
    int* surf_idx = new int[nnz];
    for (long int i = 0; i < nnz; i++) {
        surf_idx[i] = static_cast<int>(data[i]);
    }

    double* surf_pts = matio.GetMATData_Double(filename.c_str(), "surf_points", nnz, dim);
    double* close_pts = matio.GetMATData_Double(filename.c_str(), "close_points", nnz, dim);
    double* deformed_pts = matio.GetMATData_Double(filename.c_str(), "deform_points", nnz, dim);
    double* coords = matio.GetMATData_Double(filename.c_str(), "nnz_coors_3D", nnz, dim);

    float** surf_points = allocate2D<float>(nnz, dim);
    float** close_points = allocate2D<float>(nnz, dim);
    float** deformed_points = allocate2D<float>(nnz, dim);
    int** nnz_coors_3D = allocate2D<int>(nnz, dim);

    for (long int i = 0; i < dim; i++)
    {
        for (long int j = 0; j < nnz; j++)
        {
            // 处理以列为主序 (Column-major) 的展平数组
            long int idx = i * nnz + j;
            surf_points[j][i]     = static_cast<float>(surf_pts[idx]);
            close_points[j][i]    = static_cast<float>(close_pts[idx]);
            deformed_points[j][i] = static_cast<float>(deformed_pts[idx]);
            nnz_coors_3D[j][i]    = static_cast<int>(coords[idx]);
        }
    }

    cout << nnz_coors_3D[0][0] << " " << nnz_coors_3D[0][1] << " " << nnz_coors_3D[0][2] << endl;
    cout << surf_points[0][0] << " " << surf_points[0][1] << " " << surf_points[0][2] << endl;
    cout << close_points[0][0] << " " << close_points[0][1] << " " << close_points[0][2] << endl;
    
    cout << "Constructing COO mtx ..." << endl;
    laplace.SetInputDatas(nnz, surf_idx, close_points, deformed_points, nnz_coors_3D, size);
    laplace.Update();
    laplace.SaveMTX2MAT(coo_mtx_filename.c_str());
    laplace.GetOutputDatas(mtx_rows, mtx_cols, mtx_val);

    // 内存释放
    delete[] surf_idx;
    nnz_coors_3D = free2D(nnz_coors_3D, nnz);
    surf_points = free2D(surf_points, nnz);
    close_points = free2D(close_points, nnz);
    deformed_points = free2D(deformed_points, nnz);

    cout << "Constructing COO mtx Finished" << endl;
    return 0;
}