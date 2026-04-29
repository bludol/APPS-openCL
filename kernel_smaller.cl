#include "ocl_image.h"

__kernel void half_size( __global OCLImage *t_src, __global OCLImage *t_dst )
{
    size_t x = get_global_id( 0 );
    size_t y = get_global_id( 1 );
    if ( x >= t_dst->m_size.x || y >= t_dst->m_size.y ) return;

    uchar4 pixel = t_src->at4( y * 2, x * 2 );
    t_dst->at4( y, x ) = pixel;
}