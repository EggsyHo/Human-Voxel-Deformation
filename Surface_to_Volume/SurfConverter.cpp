#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>

#include <vtkSmartPointer.h>
#include <vtkSTLReader.h> 
#include <vtkPolyData.h>
#include <vtkImageData.h>
#include <vtkPoints.h>
#include <vtkMath.h>
#include <vtkPolyDataToImageStencil.h>
#include <vtkImageStencil.h>
#include <vtkPointData.h>
#include <vtkTransformPolyDataFilter.h>
#include <vtkTransform.h>

void readSurffile(const std::string& filename, vtkPolyData* data);
void VoxelerPolyDataSurface(vtkPolyData* pd, double resolution[3], const std::string& filename_dim, const std::string& filename_ima);
void WriteImageFile(const std::string& filename_dim, const std::string& filename_ima, vtkImageData* data);

double scale = 1.0;

int main()
{
    double spacing[3] = {1.0, 1.0, 1.0};
    double bounds[6] = {0.0};
    int dimensions[3] = {-1};
    
    const std::string obj_filename = "";
    const std::string filename_dim = "";
    const std::string filename_ima = "";

    vtkSmartPointer<vtkPolyData> object = vtkSmartPointer<vtkPolyData>::New();
    
    std::cout << "Root will load <" << obj_filename << ">\n";
    readSurffile(obj_filename, object);
    std::cout << "Root load <" << obj_filename << "> finished.\n";
    
    object->GetBounds(bounds);
    std::cout << "Object boundary is X: " << bounds[0] << " ~ " << bounds[1] << ".\n"
              << "                   Y: " << bounds[2] << " ~ " << bounds[3] << ".\n"
              << "                   Z: " << bounds[4] << " ~ " << bounds[5] << ".\n";

    dimensions[0] = static_cast<int>(std::ceil(bounds[1] - bounds[0]) / spacing[0]) + 1;
    dimensions[1] = static_cast<int>(std::ceil(bounds[3] - bounds[2]) / spacing[1]) + 1;
    dimensions[2] = static_cast<int>(std::ceil(bounds[5] - bounds[4]) / spacing[2]) + 1;
    
    std::cout << "Volume data dimension is (" << dimensions[0] << " x " << dimensions[1] << " x " << dimensions[2] << ").\n";

    VoxelerPolyDataSurface(object, spacing, filename_dim, filename_ima);

    std::cout << "I am finished my work. Converter!!!!\n";
    std::cin.get(); 
    
    return 0;
}

void readSurffile(const std::string& filename, vtkPolyData* data)
{
    double bounds[6] = {0.0};
    double dimensions[3] = {-1.0};
    double spacing[3] = {1.0, 1.0, 1.0};

    vtkSmartPointer<vtkSTLReader> sr = vtkSmartPointer<vtkSTLReader>::New();
    sr->GlobalWarningDisplayOff();
    sr->SetFileName(filename.c_str());
    sr->Update();

    vtkSmartPointer<vtkTransform> transformScale = vtkSmartPointer<vtkTransform>::New();
    transformScale->Scale(scale, scale, scale);
    
    vtkSmartPointer<vtkTransformPolyDataFilter> filterScale = vtkSmartPointer<vtkTransformPolyDataFilter>::New();
    filterScale->SetInputData(sr->GetOutput());
    filterScale->SetTransform(transformScale);
    filterScale->Update();
    
    filterScale->GetOutput()->GetBounds(bounds);
    dimensions[0] = std::ceil(bounds[1] - bounds[0]) / spacing[0] + 1;
    dimensions[1] = std::ceil(bounds[3] - bounds[2]) / spacing[1] + 1;
    dimensions[2] = std::ceil(bounds[5] - bounds[4]) / spacing[2] + 1;

    vtkSmartPointer<vtkTransform> transformTranslateRot = vtkSmartPointer<vtkTransform>::New();
    transformTranslateRot->Translate(-dimensions[0]/2.0 - bounds[0],
                                     -dimensions[1]/2.0 - bounds[2],
                                     -dimensions[2]/2.0 - bounds[4]);
    transformTranslateRot->RotateZ(90);

    vtkSmartPointer<vtkTransformPolyDataFilter> filterFinal = vtkSmartPointer<vtkTransformPolyDataFilter>::New();
    filterFinal->SetInputData(filterScale->GetOutput());
    filterFinal->SetTransform(transformTranslateRot);
    filterFinal->Update();

    data->DeepCopy(filterFinal->GetOutput());
}

void VoxelerPolyDataSurface(vtkPolyData* pd, double resolution[3], const std::string& filename_dim, const std::string& filename_ima)
{
    double bounds[6] = {0.0};
    pd->GetBounds(bounds);
    
    vtkSmartPointer<vtkImageData> whiteImage = vtkSmartPointer<vtkImageData>::New(); 
    double spacing[3] = { resolution[0], resolution[1], resolution[2] };
    whiteImage->SetSpacing(spacing);

    int dim[3];
    for (int i = 0; i < 3; i++) {
        dim[i] = static_cast<int>(std::ceil((bounds[i * 2 + 1] - bounds[i * 2]) / spacing[i]));
    }
    whiteImage->SetDimensions(dim);
    whiteImage->SetExtent(0, dim[0] - 1, 0, dim[1] - 1, 0, dim[2] - 1);

    double origin[3];
    origin[0] = bounds[0] + spacing[0] / 2.0;
    origin[1] = bounds[2] + spacing[1] / 2.0;
    origin[2] = bounds[4] + spacing[2] / 2.0;
    whiteImage->SetOrigin(origin);
    
    whiteImage->AllocateScalars(VTK_UNSIGNED_CHAR, 1);
    
    unsigned char inval = 200;
    unsigned char outval = 0;
    vtkIdType count = whiteImage->GetNumberOfPoints();
    unsigned char* rawPtr = static_cast<unsigned char*>(whiteImage->GetScalarPointer());
    std::fill(rawPtr, rawPtr + count, inval);

    vtkSmartPointer<vtkPolyDataToImageStencil> pol2stenc = vtkSmartPointer<vtkPolyDataToImageStencil>::New();
    pol2stenc->SetInputData(pd);
    pol2stenc->SetOutputOrigin(origin);
    pol2stenc->SetOutputSpacing(spacing);
    pol2stenc->SetOutputWholeExtent(whiteImage->GetExtent());
    pol2stenc->Update();

    vtkSmartPointer<vtkImageStencil> imgstenc = vtkSmartPointer<vtkImageStencil>::New();
    imgstenc->SetInputData(whiteImage);
    imgstenc->SetStencilData(pol2stenc->GetOutput());
    imgstenc->ReverseStencilOff();
    imgstenc->SetBackgroundValue(outval);
    imgstenc->Update();

    vtkImageData* data = imgstenc->GetOutput();
    WriteImageFile(filename_dim, filename_ima, data);
}

void WriteImageFile(const std::string& filename_dim, const std::string& filename_ima, vtkImageData* data)
{
    int dims[3] = {0}; 
    double spacing[3] = {0.1, 0.1, 0.1}; 
    
    std::cout << "SAVE IMA FILE -- " << filename_ima << "\n"
              << "              -- " << filename_dim << "\n";
              
    data->GetDimensions(dims);

    std::ofstream dimFile(filename_dim);
    if (!dimFile.is_open()) {
        std::cerr << "Error: Cannot open dim file for writing!\n";
        return;
    }
    dimFile << dims[0] << " " << dims[1] << " " << dims[2] << "\n-type U8\n";
    dimFile << "-dx " << spacing[0] << "\n";
    dimFile << "-dy " << spacing[1] << "\n";
    dimFile << "-dz " << spacing[2] << "\n";
    dimFile.close();
    
    std::cout << "*** Save dim file finished ...  \n*** Write ima file ...\n";

    int ext[6];
    data->GetExtent(ext);
    std::cout << "Data Extent is " << ext[0] << " " << ext[1] << " " << ext[2] << " " << ext[3] << " " << ext[4] << " " << ext[5] << "\n";

    std::ofstream imaFile(filename_ima, std::ios::binary);
    if (!imaFile.is_open()) {
        std::cerr << "Error: Cannot open ima file for writing!\n";
        return;
    }

    vtkIdType totalVoxels = dims[0] * dims[1] * dims[2];
    unsigned char* pData = static_cast<unsigned char*>(data->GetScalarPointer());
    
    imaFile.write(reinterpret_cast<char*>(pData), totalVoxels * sizeof(unsigned char));
    
    if (imaFile.bad()) {
        std::cerr << "--Error: Write failed during block write.\n";
    }
    imaFile.close();
}