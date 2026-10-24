#version 440

layout(location = 0) in vec2 v_tc;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 mvp;
    mat4 yuv2rgb;  // (Y, Cb, Cr, 1) -> RGB, range and matrix folded in (set from the server's welcome)
    vec4 params;   // x = opacity, y = 1 when the chroma plane is Cr,Cb (NV21)
};

layout(binding = 1) uniform sampler2D texY;
layout(binding = 2) uniform sampler2D texUV;

void main()
{
    float y = texture(texY, v_tc).r;
    vec2 c = texture(texUV, v_tc).rg;
    c = mix(c, c.yx, params.y);
    vec3 rgb = (yuv2rgb * vec4(y, c, 1.0)).rgb;
    fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0) * params.x;
}
