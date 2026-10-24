#version 440

layout(location = 0) in vec2 position;   // item coordinates
layout(location = 1) in vec2 texcoord;

layout(location = 0) out vec2 v_tc;

layout(std140, binding = 0) uniform buf {
    mat4 mvp;
    mat4 yuv2rgb;
    vec4 params;   // x = opacity
};

void main()
{
    v_tc = texcoord;
    gl_Position = mvp * vec4(position, 0.0, 1.0);
}
