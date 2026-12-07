#include <stddef.h>
#include <stdint.h>

void move_pixels(uint8_t *image, int height, int width, int radius,
                 int passes, const int64_t *offsets)
{
    size_t index = 0;
    for (int pass = 0; pass < passes; ++pass) {
        for (int h = height - radius; h > radius; --h) {
            for (int w = width - radius; w > radius; --w) {
                const int dx = (int)offsets[index++];
                const int dy = (int)offsets[index++];
                const size_t to = 3u * ((size_t)h * (size_t)width + (size_t)w);
                const size_t from = 3u * ((size_t)(h + dy) * (size_t)width
                                        + (size_t)(w + dx));
                image[to] = image[from];
                image[to + 1] = image[from + 1];
                image[to + 2] = image[from + 2];
            }
        }
    }
}
