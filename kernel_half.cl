#include "ocl_image.h"

__kernel void half_light_dark( __global OCLImage *t_ocl_img )
{
    size_t x = get_global_id( 0 );
    size_t y = get_global_id( 1 );
    if ( x >= t_ocl_img->m_size.x || y >= t_ocl_img->m_size.y ) return;

    uchar4 pixel = t_ocl_img->at4( y, x );

    if ( x < t_ocl_img->m_size.x / 2 ) {
        pixel.x = min(255, (int)(pixel.x * 1.5f));
        pixel.y = min(255, (int)(pixel.y * 1.5f));
        pixel.z = min(255, (int)(pixel.z * 1.5f));
    } else {
        pixel.x = pixel.x / 2;
        pixel.y = pixel.y / 2;
        pixel.z = pixel.z / 2;
    }

    size_t index = y * t_ocl_img->m_size.x + x;
    ((__global uchar4*)t_ocl_img->m_data)[index] = pixel; 
}