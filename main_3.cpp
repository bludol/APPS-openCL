/** *************************************************************************
 *
 * Demo program for teaching the course 
 * Computer Architectures and Parallel Systems.
 *
 * GPU Programming using OpenCL
 *
 * 02/2026, Petr Olivka, Dep. of Computer Science, FEI, VSB-TU Ostrava
 * petr.olivka@vsb.cz
 * https:/poli.cs.vsb.cz/edu/apps
 *
 * Rotation of BGR->RGB colors in image. 
 * Program will create image with color gradient or load image from a file. 
 * 
 ***************************************************************************/

#include <cstdlib>
#include <ostream>
#include <unistd.h>
#include <iostream>
#include <math.h>

#include <opencv2/opencv.hpp>
#include <opencv2/core/core_c.h>
#include <opencv2/core/mat.hpp>

#include <CL/opencl.hpp> 

#include "ocl_utils.h"
#include "ocl_image.h"
#include "ocl_svm_mat_allocator.h"

#define KERNEL_SPV      "kernel_3.spv"
#define KERNEL_PREFIX   "gpu_"

// **************************************************************************
// gpu_ function for kernel.
// Kernel name is automatically created from this function name
// removing prefix gpu_.
// 
// BGR colors rotation.
// Kernel header from kernel*.cl:
//__kernel void rotate_bgr(            __global OCLImage *t_ocl_img )

cl_int gpu_execute_1arg( cl::Program &t_program, const char* kernel_name, OCLImage *t_img ) {
    cl_int l_err;
    cl::Kernel l_kern( t_program, kernel_name, &l_err ); CL_ERR_R( l_err );

    l_err = l_kern.setArg( 0, t_img ); CL_ERR_R( l_err );
    // Důležité: Musíme GPU říct o všech SVM ukazatelích
    l_kern.setSVMPointers( { t_img, t_img->m_data } );

    cl::CommandQueue defQueue = cl::CommandQueue::getDefault();
    int l_wg_size_x = 16, l_wg_size_y = 16;
    int l_gr_size_x = ( t_img->m_size.x + ( l_wg_size_x - 1 ) ) / l_wg_size_x * l_wg_size_x;
    int l_gr_size_y = ( t_img->m_size.y + ( l_wg_size_y - 1 ) ) / l_wg_size_y * l_wg_size_y;

    l_err = defQueue.enqueueNDRangeKernel( l_kern, cl::NDRange( 0, 0 ), 
            cl::NDRange( l_gr_size_x, l_gr_size_y ), cl::NDRange( l_wg_size_x, l_wg_size_y ) ); CL_ERR_R( l_err );
    defQueue.finish();
    return CL_SUCCESS;
}

// Pomocná funkce pro 2 argumenty (out-of-place)
cl_int gpu_execute_2args( cl::Program &t_program, const char* kernel_name, OCLImage *t_src, OCLImage *t_dst, bool map_to_dst = false ) {
    cl_int l_err;
    cl::Kernel l_kern( t_program, kernel_name, &l_err ); CL_ERR_R( l_err );

    l_err = l_kern.setArg( 0, t_src ); CL_ERR_R( l_err );
    l_err = l_kern.setArg( 1, t_dst ); CL_ERR_R( l_err );
    l_kern.setSVMPointers( { t_src, t_src->m_data, t_dst, t_dst->m_data } );

    cl::CommandQueue defQueue = cl::CommandQueue::getDefault();
    int l_wg_size_x = 16, l_wg_size_y = 16;
    
    OCLImage* target_dim = map_to_dst ? t_dst : t_src;
    int l_gr_size_x = ( target_dim->m_size.x + ( l_wg_size_x - 1 ) ) / l_wg_size_x * l_wg_size_x;
    int l_gr_size_y = ( target_dim->m_size.y + ( l_wg_size_y - 1 ) ) / l_wg_size_y * l_wg_size_y;

    l_err = defQueue.enqueueNDRangeKernel( l_kern, cl::NDRange( 0, 0 ), 
            cl::NDRange( l_gr_size_x, l_gr_size_y ), cl::NDRange( l_wg_size_x, l_wg_size_y ) ); CL_ERR_R( l_err );
    defQueue.finish();
    return CL_SUCCESS;
}

int main( int t_narg, char **t_args ) {
    ocl_init( 1 );
    
    // Načtení programů
    cl::Program prog1( ocl_load_program( "kernel_half.spv" ) );
    cl::Program prog2( ocl_load_program( "kernel_rotate.spv" ) );
    cl::Program prog3( ocl_load_program( "kernel_mirror.spv" ) );
    cl::Program prog4( ocl_load_program( "kernel_smaller.spv" ) );
    
    if (!prog1() || !prog2() || !prog3() || !prog4()) {
        std::cerr << "Chyba při načítání SPV souborů!" << std::endl;
        return 1;
    }

    SVMMatAllocator svmallocator;
    cv::Mat::setDefaultAllocator( &svmallocator );

    cv::Mat l_cv_img;
    if ( t_narg > 1 ) {
        cv::Mat temp_img = cv::imread( t_args[1], cv::IMREAD_COLOR ); 
        if ( temp_img.empty() ) {
            std::cerr << "Nelze otevrit obrazek: " << t_args[1] << std::endl;
            return 1;
        }
        cv::cvtColor( temp_img, l_cv_img, cv::COLOR_BGR2BGRA );
    } else {
        l_cv_img = cv::Mat( 321, 432, CV_8UC4, cv::Scalar(100, 150, 200, 0) );
    }

    // POZOR: Vynucení spojitosti dat (odstraní padding z imread)
    if (!l_cv_img.isContinuous()) l_cv_img = l_cv_img.clone();

    cv::imshow( "0. Puvodni", l_cv_img );

    OCLImage *l_ocl_img_src = ocl_svm_malloc< OCLImage >();
    l_ocl_img_src->m_size.x = l_cv_img.cols;
    l_ocl_img_src->m_size.y = l_cv_img.rows;
    l_ocl_img_src->m_data = l_cv_img.data;

    // --- ÚKOL 1: Světlo/Tma ---
    cv::Mat l_cv_img_1 = l_cv_img.clone(); // clone zajistí SVM paměť i spojitost
    OCLImage *l_ocl_img_1 = ocl_svm_malloc< OCLImage >();
    l_ocl_img_1->m_size.x = l_cv_img_1.cols; l_ocl_img_1->m_size.y = l_cv_img_1.rows; l_ocl_img_1->m_data = l_cv_img_1.data;
    gpu_execute_1arg( prog1, "half_light_dark", l_ocl_img_1 );
    cv::imshow( "1. Pul svetla/tmava", l_cv_img_1 );

    // --- ÚKOL 2: Otočení ---
    cv::Mat l_cv_img_2( l_cv_img.cols, l_cv_img.rows, CV_8UC4 );
    OCLImage *l_ocl_img_2 = ocl_svm_malloc< OCLImage >();
    l_ocl_img_2->m_size.x = l_cv_img_2.cols; l_ocl_img_2->m_size.y = l_cv_img_2.rows; l_ocl_img_2->m_data = l_cv_img_2.data;
    gpu_execute_2args( prog2, "rotate_90", l_ocl_img_src, l_ocl_img_2, false );
    cv::imshow( "2. Otoceni 90", l_cv_img_2 );

    // --- ÚKOL 3: Zrcadlení ---
    cv::Mat l_cv_img_3 = cv::Mat::zeros(l_cv_img.rows, l_cv_img.cols, CV_8UC4);
    OCLImage *l_ocl_img_3 = ocl_svm_malloc< OCLImage >();
    l_ocl_img_3->m_size.x = l_cv_img_3.cols; l_ocl_img_3->m_size.y = l_cv_img_3.rows; l_ocl_img_3->m_data = l_cv_img_3.data;
    gpu_execute_2args( prog3, "mirror_v", l_ocl_img_src, l_ocl_img_3, false );
    cv::imshow( "3. Zrcadleni", l_cv_img_3 );

    // --- ÚKOL 4: Zmenšení ---
    cv::Mat l_cv_img_4( l_cv_img.rows / 2, l_cv_img.cols / 2, CV_8UC4 );
    OCLImage *l_ocl_img_4 = ocl_svm_malloc< OCLImage >();
    l_ocl_img_4->m_size.x = l_cv_img_4.cols; l_ocl_img_4->m_size.y = l_cv_img_4.rows; l_ocl_img_4->m_data = l_cv_img_4.data;
    gpu_execute_2args( prog4, "half_size", l_ocl_img_src, l_ocl_img_4, true );
    cv::imshow( "4. Polovicni", l_cv_img_4 );

    cv::waitKey( 0 );

    ocl_svm_free( l_ocl_img_src );
    ocl_svm_free( l_ocl_img_1 ); ocl_svm_free( l_ocl_img_2 );
    ocl_svm_free( l_ocl_img_3 ); ocl_svm_free( l_ocl_img_4 );
    return 0;
}