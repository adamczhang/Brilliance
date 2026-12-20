// Upstream de1790ac removed the LDS split. Keep the private Windows hook so
// mix_emit uses its ordinary MIX_SPLIT branch and sets rc before checking it.
template <int HC, int RB>
constexpr bool try_mix_lds(RadStream, const RadTensor&, const RadTensor&, const MixOut&,
                           long long, float*, int, bool, int&) {
    return false;
}
