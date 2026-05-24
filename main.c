#include <stdio.h>
#include "include/matrix2d.h"
#include "include/utils.h"
#include "include/nn.h"

DATA_TYPE data[] = {
    0.f, 0.f, 0.f,
    0.f, 1.f, 0.f,
    1.f, 0.f, 0.f,
    1.f, 1.f, 1.f};

int main(void)
{

    Mat2D inp = (Mat2D){.rows = 4, .cols = 2, .stride = 3, .data = data};
    Mat2D out = (Mat2D){.rows = 4, .cols = 1, .stride = 3, .data = &data[2]};
    NeuronLayer layer01 = neuron_layer(4, 2, sigmoidf);
    NeuronLayer layer02 = neuron_layer(1, 4, sigmoidf);

    // mat2d_fill(layer01.weights, 1);
    // mat2d_fill(layer01.bias, 0);

    neuron_print_layer(layer01);
    for (int i = 0; i < 300; i++)
    {
        for (int m = 0; m < 4; m++)
        {
            mat2d_transfer(layer01.input, mat2d_slice(inp, m, 0, 1, inp.cols));
            neuron_forward(&layer01);
            mat2d_transfer(layer02.input, layer01.output);
            neuron_forward(&layer02);

            Mat2D r = mat2d_slice(out, m, 0, 1, out.cols);
            Mat2D loss02 = neuron_learn(&layer02, r);

            MAT_PRINT(loss02);

            // printf("loss:%f\n", MAT2D_POS(loss02, 0, 0));
            
            neuron_learn_hidden_layer(&layer01, loss02);
            
            mat2d_free(loss02);
        }
    }
    neuron_print_layer(layer01);
    neuron_print_layer(layer02);

    for (int m = 0; m < 4; m++)
    {
        Mat2D d = mat2d_slice(inp, m, 0, 1, inp.cols);
        mat2d_transfer(layer01.input, d);
        neuron_forward(&layer01);
        mat2d_transfer(layer02.input, layer01.output);
        neuron_forward(&layer02);

        printf("b1:%.2f\tb2:%.2f\tresult:%.2f\n", MAT2D_POS(d, 0, 0), MAT2D_POS(d, 0, 1), MAT2D_POS(layer02.output, 0, 0));
    }

    return 0;
}