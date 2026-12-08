#include <metal_stdlib>
using namespace metal;

// Each workgroup reuses a 16x16 activation tile and a 16x16 weight tile.
kernel void matmul(
    device const half* input [[buffer(0)]], device const half* weights [[buffer(1)]],
    constant uint* dims [[buffer(2)]], device half* out [[buffer(3)]],
    device const half* bias [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup half tile_input[16][16];
    threadgroup half tile_weights[16][16];
    uint k = dims[0], n = dims[1], rows = dims[3];
    uint column_tiles = (n + 15) / 16;
    uint y = lane / 16, x = lane % 16;
    uint row = (group / column_tiles) * 16 + y;
    uint col = (group % column_tiles) * 16 + x;
    float sum = 0.0f;
    for (uint begin = 0; begin < k; begin += 16) {
        tile_input[y][x] = row < rows && begin + x < k ? input[row * k + begin + x] : half(0);
        tile_weights[y][x] = col < n && begin + y < k ? weights[(begin + y) * n + col] : half(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; ++i)
            sum += float(tile_input[y][i]) * float(tile_weights[i][x]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < rows && col < n)
        out[row * n + col] = half(sum + (dims[2] ? float(bias[col]) : 0.0f));
}

// A 256-thread group computes 32 outputs and splits each dot product eight ways.
kernel void matvec_tiled(
    device const half* input [[buffer(0)]], device const half* weights [[buffer(1)]],
    constant uint* dims [[buffer(2)]], device half* out [[buffer(3)]],
    device const half* bias [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[256];
    uint col = group * 32 + lane % 32;
    uint partition = lane / 32;
    float sum = 0.0f;
    if (col < dims[1]) {
        for (uint i = partition; i < dims[0]; i += 8)
            sum += float(input[i]) * float(weights[i * dims[1] + col]);
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition == 0 && col < dims[1]) {
        for (uint i = 1; i < 8; ++i)
            sum += partial[i * 32 + lane];
        out[col] = half(sum + (dims[2] ? float(bias[col]) : 0.0f));
    }
}

kernel void normalize(
    device const half* x [[buffer(0)]], device const half* weight [[buffer(1)]],
    constant uint& width [[buffer(2)]], constant float& eps [[buffer(3)]],
    device half* out [[buffer(4)]], uint row [[thread_position_in_grid]]
) {
    uint offset = row * width;
    float sum = 0;
    for (uint i = 0; i < width; ++i) {
        float value = x[offset + i];
        sum += value * value;
    }
    float scale = rsqrt(sum / float(width) + eps);
    for (uint i = 0; i < width; ++i)
        out[offset + i] = half(float(x[offset + i]) * scale * float(weight[i]));
}

kernel void rotate(
    device const half* x [[buffer(0)]], constant uint* dims [[buffer(1)]],
    constant float& theta [[buffer(2)]], device half* out [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    uint pos = id / (dims[0] / 2) % dims[1] + dims[2];
    uint pair = id % (dims[0] / 2);
    float angle = float(pos) * pow(theta, -2.0f * float(pair) / float(dims[0]));
    float a = x[2 * id], b = x[2 * id + 1];
    out[2 * id] = half(a * cos(angle) - b * sin(angle));
    out[2 * id + 1] = half(a * sin(angle) + b * cos(angle));
}

kernel void attention(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], constant uint* dims [[buffer(3)]],
    device half* out [[buffer(4)]], uint id [[thread_position_in_grid]]
) {
    uint width = dims[0], query_len = dims[1], key_len = dims[2], stride = dims[3];
    uint head = id / (width * query_len);
    uint pos = id / width % query_len;
    uint kv_head = head / dims[4];
    uint limit = key_len - query_len + pos + 1;
    float maximum = -INFINITY, total = 0, weighted = 0;
    float scale = rsqrt(float(width));
    uint query = (head * query_len + pos) * width;
    for (uint j = 0; j < limit; ++j) {
        uint key = (kv_head * stride + j) * width;
        float score = 0;
        for (uint i = 0; i < width; ++i)
            score += float(q[query + i]) * float(k[key + i]);
        score *= scale;
        float next_max = max(maximum, score);
        float rescale = exp(maximum - next_max);
        float probability = exp(score - next_max);
        total = total * rescale + probability;
        weighted = weighted * rescale + probability * float(v[key + id % width]);
        maximum = next_max;
    }
    out[id] = half(weighted / total);
}

kernel void swiglu(
    device const half* gate [[buffer(0)]], device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]], uint id [[thread_position_in_grid]]
) {
    float x = gate[id];
    out[id] = half(x / (1.0f + exp(-x)) * float(up[id]));
}

kernel void residual(
    device const half* x [[buffer(0)]], device const half* y [[buffer(1)]],
    device half* out [[buffer(2)]], uint id [[thread_position_in_grid]]
) {
    out[id] = half(float(x[id]) + float(y[id]));
}

// Each group handles eight vocabulary rows, with 32 lanes reading each row contiguously.
kernel void project_logits(
    device const half* hidden [[buffer(0)]], device const half* weight [[buffer(1)]],
    constant uint* dims [[buffer(2)]], device float* out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float partial[256];
    uint row = group * 8 + lane / 32;
    uint column = lane % 32;
    float score = 0.0f;
    if (row < dims[1]) {
        for (uint i = column; i < dims[0]; i += 32)
            score += float(hidden[i]) * float(weight[row * dims[0] + i]);
    }
    partial[lane] = score;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (column == 0 && row < dims[1]) {
        for (uint i = 1; i < 32; ++i)
            score += partial[lane + i];
        out[row] = score;
    }
}

kernel void lookup_embedding(
    device const half* table [[buffer(0)]],
    device const int* tokens [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    device half* output [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    output[id] = table[uint(tokens[id / width]) * width + id % width];
}
