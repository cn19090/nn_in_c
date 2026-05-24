#ifndef UTILS_H
#define UTILS_H

#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
static bool srand_has_inited = false;

float randf()
{
    if (!srand_has_inited)
    {
        srand_has_inited = true;
        srand(time(NULL));
    }
    return ((float)rand()) / RAND_MAX;
}

float sigmoidf(float x)
{
    return 1.f / (1 + expf(-x));
}

float derivative_of_sigmoidf(float x)
{
    float m = 1 + expf(-x);
    return expf(-x) / (m * m);
}

float square(float x)
{
    return x * x;
}

float derivative(float x, float eipson, float (*func)(float x))
{
    return (func(x + eipson) - func(x)) / eipson;
}

#endif // !UTILS_H