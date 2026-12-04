#include "MXFP4/mxfp4.hpp"

#include <array>
#include <stdexcept>

int main() {
    Quantizations::MXFP4 codec;
    Mln::Sdk::Weight weight{.name = "weight", .shape = {1, 32}};
    Mln::Sdk::Codec::Scheme scheme;
    constexpr std::array<float, 8> values{0.0f, 0.5f, 1.0f, 1.5f,
                                          2.0f, 3.0f, 4.0f, 6.0f};
    std::array<float, 32> input{};
    for (std::size_t index = 0; index < input.size(); ++index) {
        const float value = values[index % values.size()];
        input[index] = index < 16 ? value : -value;
    }
    const auto encoded = codec.encode(input, weight, scheme);
    if (encoded.size() != 2 || encoded[0].suffix != ".q" ||
        encoded[0].bytes.size() != 16 || encoded[1].suffix != ".scale" ||
        encoded[1].bytes != std::vector<std::uint8_t>{127})
        throw std::runtime_error("MXFP4 component layout is invalid");
    for (std::size_t index = 0; index < input.size(); ++index) {
        const std::uint8_t byte = encoded[0].bytes[index / 2];
        const std::uint8_t code = (index & 1) == 0 ? byte & 0x0f : byte >> 4;
        const std::uint8_t magnitude = static_cast<std::uint8_t>(index % values.size());
        const std::uint8_t expected =
            static_cast<std::uint8_t>(magnitude | (index >= 16 && magnitude ? 8 : 0));
        if (code != expected)
            throw std::runtime_error("MXFP4 E2M1 encoding is invalid");
    }
}
