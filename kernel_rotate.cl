#include "ocl_image.h"

__kernel void rotate_90( __global OCLImage *t_src, __global OCLImage *t_dst )
{
    size_t x = get_global_id( 0 );
    size_t y = get_global_id( 1 );
    if ( x >= t_src->m_size.x || y >= t_src->m_size.y ) return;

    uchar4 pixel = t_src->at4( y, x );
    size_t dst_x = t_src->m_size.y - 1 - y;
    size_t dst_y = x;
    t_dst->at4( dst_y, dst_x ) = pixel;
}