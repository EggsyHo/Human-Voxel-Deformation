#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <igl/read_triangle_mesh.h>
#include <igl/writeOBJ.h>
#include <igl/per_vertex_normals.h>
#include <igl/cotmatrix.h>
#include <igl/cotmatrix_entries.h>
#include <igl/massmatrix.h>
#include <igl/slice.h>
#include <igl/slice_into.h>
#include <igl/invert_diag.h>
#include <igl/opengl/glfw/Viewer.h>
#include <igl/opengl/glfw/imgui/ImGuiMenu.h>
#include <igl/Timer.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>

using namespace Eigen;
using namespace std;

enum class InitScheme { Handle = 0, Poisson = 1, Bilaplacian = 2 };

struct AppState {
    MatrixXd V, V1, C, LV0, LV1, rhs;
    MatrixXi F;
    SparseMatrix<double> L, A, M, M_inv;
    VectorXd area;
    
    std::vector<int> B;
    std::vector<VectorXd> constrPositions;
    std::string save_name = "output";

    InitScheme init = InitScheme::Handle;
    int max_iters = 2000;
    float lambda = 0.0f;
    const double convergence_thresh = 0.0001;
    
    int metric_iters = 0;
    double metric_time = 0.0, metric_fac_time = 0.0;
} state;

class ConstrainedLinearSolver {
public:
    MatrixXd xB;
    VectorXi I, B;
    MatrixXd b2;
    Vector3i R3;
    SimplicialLDLT<SparseMatrix<double>> chol;

    ConstrainedLinearSolver(const SparseMatrix<double>& A, const std::vector<int>& constr, const std::vector<VectorXd>& values) {
        R3 << 0, 1, 2;

        std::vector<int> range(constr.size());
        std::iota(range.begin(), range.end(), 0);
        std::sort(range.begin(), range.end(), [&](int i, int j) { return constr[i] < constr[j]; });

        if (!values.empty()) {
            xB.resize(values.size(), values[0].size());
            B.resize(constr.size());
        }

        int cnt = 0;
        for (int i : range) {
            B(cnt) = constr[i];
            xB.row(cnt) = values[i];
            ++cnt;
        }

        std::vector<int> rangeFull(A.cols());
        std::iota(rangeFull.begin(), rangeFull.end(), 0);
        I.resize(A.cols() - constr.size());
        std::set_difference(rangeFull.begin(), rangeFull.end(), B.data(), B.data() + B.size(), I.data());

        SparseMatrix<double> AII, AIB;
        igl::slice(A, I, I, AII);
        chol.compute(AII);

        igl::slice(A, I, B, AIB);
        b2 = AIB * xB;
    }

    void solve(const MatrixXd& b, MatrixXd& x) {
        MatrixXd bI;
        igl::slice(b, I, R3, bI);
        MatrixXd xI = chol.solve(bI - b2);

        x.resizeLike(b);
        igl::slice_into(xB, B, R3, x);
        igl::slice_into(xI, I, R3, x);
    }
};

struct EdgeSR {
    int vertex_pos;
    int vertex_neg;
    int rid;
    double w;
};

void ComputeSpokesAndRims(const MatrixXd& V, const MatrixXi& F, const MatrixXd& C, std::vector<std::vector<EdgeSR>>& edgeSets) {
    edgeSets.clear();
    edgeSets.resize(V.rows());

    for (int i = 0; i < F.rows(); i++) {
        for (int e = 0; e < 3; e++) {
            int j1 = (e + 1) % 3;
            int j2 = (e + 2) % 3;
            int vi = F(i, j1);
            int vj = F(i, j2);
            int vk = F(i, e);
            double weight = C(i, e) / 3.0;

            edgeSets[vi].push_back({vi, vj, vi, weight});
            edgeSets[vi].push_back({vi, vj, vj, weight});
            edgeSets[vi].push_back({vi, vj, vk, weight});

            edgeSets[vj].push_back({vj, vi, vi, weight});
            edgeSets[vj].push_back({vj, vi, vj, weight});
            edgeSets[vj].push_back({vj, vi, vk, weight});
        }
    }
}

void ComputeOptimalRotations(const MatrixXd& V0, const MatrixXd& V1, const std::vector<std::vector<EdgeSR>>& edgeSets, std::vector<Matrix3d>& rot) {
    rot.assign(V0.rows(), Matrix3d::Zero());

    for (const auto& edgeSet : edgeSets) {
        for (const auto& e : edgeSet) {
            Vector3d e0 = V0.row(e.vertex_pos) - V0.row(e.vertex_neg);
            Vector3d e1 = V1.row(e.vertex_pos) - V1.row(e.vertex_neg);
            rot[e.rid] += e.w * e0 * e1.transpose();
        }
    }

    Matrix3d flip = Matrix3d::Identity();
    flip(2, 2) = -1.0;
    
    for (int i = 0; i < V0.rows(); ++i) {
        JacobiSVD<Matrix3d> svd(rot[i], ComputeFullU | ComputeFullV);
        rot[i] = svd.matrixV() * svd.matrixU().transpose();
        if (rot[i].determinant() < 0) {
            rot[i] = svd.matrixV() * flip * svd.matrixU().transpose();
        }
    }
}

void AssembleRHS(const MatrixXd& V0, const MatrixXd& LV0, const std::vector<std::vector<EdgeSR>>& eSets, 
                 const SparseMatrix<double>& L, const std::vector<Matrix3d>& R, double lambda, MatrixXd& rhs) {
    rhs.setZero(V0.rows(), 3);

    if (1.0 - lambda > 0.0) {
        int row = 0;
        for (const auto& edgeSet : eSets) {
            Vector3d b = Vector3d::Zero();
            for (const auto& e : edgeSet) {
                Vector3d e0 = V0.row(e.vertex_pos) - V0.row(e.vertex_neg);
                b += e.w * R[e.rid] * e0;
            }
            rhs.row(row) = (1.0 - lambda) * b;
            row++;
        }
    }
    
    if (lambda > 0.0) {
        MatrixXd b2 = MatrixXd::Zero(LV0.rows(), 3);
        for (int i = 0; i < b2.rows(); ++i) {
            b2.row(i) = R[i] * LV0.row(i).transpose();
        }
        rhs += lambda * L * state.M_inv * b2;
    }
}

void LoadExperiment(const string& mesh) {
    string path = "../data/" + mesh;
    igl::read_triangle_mesh(path, state.V, state.F);
    std::cout << "Mesh loaded, Norm: " << state.V.norm() << "\n";

    if (mesh == "square_21_spikes.off") {
        for (int i = 0; i < 42; ++i) {
            state.B.push_back(i);
            RowVector3d p = state.V.row(i);
            p(1) += 0.5;
            state.constrPositions.push_back(p);
        }
        for (int i = 399; i < state.V.rows(); ++i) {
            state.B.push_back(i);
            state.constrPositions.push_back(state.V.row(i));
        }
    } 
    else if (mesh == "cactus.off") {
        Matrix3d def_r;
        def_r << 0.999641, 0.021031, 0.016579, -0.022776, 0.342021, 0.939416, 0.014087, -0.939457, 0.342378;
        Vector3d def_t(-0.019322, -0.134331, 0.821073);
        
        std::vector<int> fixed = { 200, 266, 276, 5190 };
        std::vector<int> handle = { 58, 84, 85, 5237 };
        
        for (int idx : fixed) { state.B.push_back(idx); state.constrPositions.push_back(state.V.row(idx)); }
        for (int idx : handle) { state.B.push_back(idx); state.constrPositions.push_back(def_r * state.V.row(idx).transpose() + def_t); }
    }
    else if (mesh == "bar.off") {
        Matrix3d def_r;
        def_r << -0.707107, -0.707107, 0.0, 0.707107, -0.707107, 0.0, 0.0, 0.0, 1.0;
        
        std::vector<int> fixed = { 404, 405, 3239 };
        std::vector<int> handle = { 0, 1, 2, 5368 };
        
        for (int idx : fixed) { state.B.push_back(idx); state.constrPositions.push_back(state.V.row(idx)); }
        for (int idx : handle) { state.B.push_back(idx); state.constrPositions.push_back(def_r * state.V.row(idx).transpose()); }
    }
    else if (mesh == "cylinder.off") {
        Matrix3d def_r;
        def_r << -0.5, 0.0, -0.866025, 0.0, 1.0, 0.0, 0.866025, 0.0, -0.5;
        Vector3d def_t(5.196152, 0.0, 9.0);
        
        std::vector<int> fixed = { 0, 1, 2, 4800 };
        std::vector<int> handle = { 4560, 4561, 4801 };
        
        for (int idx : fixed) { state.B.push_back(idx); state.constrPositions.push_back(state.V.row(idx)); }
        for (int idx : handle) { state.B.push_back(idx); state.constrPositions.push_back(def_r * state.V.row(idx).transpose() + def_t); }
    }
    else if (mesh == "knubbel.off") {
        MatrixXd def = MatrixXd::Zero(1, 3);
        def(0, 0) = -32.299956;
        def(0, 2) = 56.703263;
        
        for (int i = 0; i < 1810; i++) {
            state.B.push_back(i);
            state.constrPositions.push_back(state.V.row(i));
        }
        for (int i = 38793; i < state.V.rows(); i++) {
            state.B.push_back(i);
            state.constrPositions.push_back(state.V.row(i) + def.row(0));
        }
    } else {
        std::cerr << "WARNING: Unknown experiment. No specific constraints applied.\n";
    }

    ofstream file("../handles.txt");
    for (int b : state.B) file << b << " ";
}

void RunInitialization(const std::vector<std::vector<EdgeSR>>& edgeSets) {
    std::vector<Matrix3d> rot(state.V.rows(), Matrix3d::Identity());
    
    if (state.init == InitScheme::Handle) {
        state.V1 = state.V;
        return;
    } 
    
    if (state.init == InitScheme::Poisson) {
        state.A = state.L;
        AssembleRHS(state.V, state.LV0, edgeSets, state.L, rot, 0.0, state.rhs);
    } 
    else if (state.init == InitScheme::Bilaplacian) {
        state.A = state.L * state.M_inv * state.L;
        AssembleRHS(state.V, state.LV0, edgeSets, state.L, rot, 1.0, state.rhs);
    }
    
    ConstrainedLinearSolver solver(state.A, state.B, state.constrPositions);
    solver.solve(state.rhs, state.V1);
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "ERROR: Please provide path to mesh file (e.g., ./app cactus.off)\n";
        return -1;
    }

    LoadExperiment(argv[1]);

    igl::cotmatrix(state.V, state.F, state.L);
    igl::cotmatrix_entries(state.V, state.F, state.C);
    
    std::vector<std::vector<EdgeSR>> edgeSets;
    ComputeSpokesAndRims(state.V, state.F, state.C, edgeSets);
    
    state.L *= -1.0;
    state.LV0 = state.L * state.V;
    state.LV1 = state.LV0;

    igl::massmatrix(state.V, state.F, igl::MASSMATRIX_TYPE_VORONOI, state.M);
    state.area = state.M.diagonal().eval();
    
    state.M /= state.area.sum();
    state.M *= state.V.rows();
    state.area /= state.area.sum();
    state.area *= state.V.rows();
    
    igl::invert_diag(state.M, state.M_inv);

    MatrixXd bc(state.constrPositions.size(), 3);
    for (size_t i = 0; i < state.constrPositions.size(); i++) {
        bc.row(i) = state.constrPositions[i];
    }

    state.V1 = state.V;

    igl::opengl::glfw::Viewer viewer;
    igl::opengl::glfw::imgui::ImGuiPlugin imgui_plugin;
    viewer.plugins.push_back(&imgui_plugin);
    igl::opengl::glfw::imgui::ImGuiMenu menu;
    imgui_plugin.widgets.push_back(&menu);

    menu.callback_draw_viewer_menu = [&]() {
        ImGui::InputFloat("Smoothness Lambda [0,1]", &state.lambda, 0, 0);
        
        int init_type = static_cast<int>(state.init);
        if (ImGui::Combo("Initialization Scheme", &init_type, "Handle\0Poisson\0Bi-Laplacian\0")) {
            state.init = static_cast<InitScheme>(init_type);
            RunInitialization(edgeSets);
            viewer.data().set_mesh(state.V1, state.F);
        }
        
        ImGui::InputInt("Max Iterations", &state.max_iters);

        if (ImGui::Button("Run ARAP Deformation", ImVec2(-1, 0))) {
            RunInitialization(edgeSets);
            
            std::vector<Matrix3d> rot(state.V.rows(), Matrix3d::Identity());
            igl::Timer time;
            time.start();

            state.A = state.lambda * state.L * state.M_inv * state.L + (1.0 - state.lambda) * state.L;
            ConstrainedLinearSolver solver(state.A, state.B, state.constrPositions);
            state.metric_fac_time = time.getElapsedTime();

            MatrixXd V_old = state.V;
            bool converged = false;
            int i = 0;
            
            while (!converged && i < state.max_iters) {
                ComputeOptimalRotations(state.V, state.V1, edgeSets, rot);
                AssembleRHS(state.V, state.LV0, edgeSets, state.L, rot, state.lambda, state.rhs);
                solver.solve(state.rhs, state.V1);

                i++;
                if ((state.V1 - V_old).norm() / state.V.norm() < state.convergence_thresh) {
                    converged = true;
                }
                V_old = state.V1;
            }
            
            state.metric_time = time.getElapsedTime();
            state.metric_iters = i;
            viewer.data().set_mesh(state.V1, state.F);
        }

        ImGui::InputText("Save File Name", state.save_name);
        if (ImGui::Button("Save .obj and Stats", ImVec2(-1, 0))) {
            igl::writeOBJ("../res/" + state.save_name + ".obj", state.V1, state.F);
            
            std::ofstream outFile("../res/" + state.save_name + ".txt");
            if (outFile) {
                outFile << "Metrics for " << state.save_name << "\n";
                outFile << state.metric_iters << " iterations until convergence (" << state.convergence_thresh << ")\n";
                outFile << "Took " << state.metric_time - state.metric_fac_time << " s, excluding " 
                        << state.metric_fac_time << " s for factorization\n";
                std::cout << "Mesh and metrics have been saved!\n";
            } else {
                std::cerr << "Failed to open the file for writing!\n";
            }
        }
    };

    MatrixXd col = MatrixXd::Constant(state.V.rows(), 3, 0.0);
    for (int f = 0; f < state.V.rows(); f++) {
        col.row(f) = RowVector3d(137/255.0, 200/255.0, 240/255.0);
    }

    viewer.data().set_mesh(state.V1, state.F);
    
    MatrixXd VN;
    igl::per_vertex_normals(state.V1, state.F, VN);
    viewer.data().set_normals(VN);
    viewer.data().set_colors(col);
    viewer.core().background_color.setOnes();
    viewer.data().point_size = 5;
    viewer.data().add_points(bc, RowVector3d(102/255.0, 12/255.0, 33/255.0));
    viewer.data().show_lines = false;
    
    viewer.launch();

    return 0;
}