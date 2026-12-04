#pragma once

#include "quant/common.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace Quantizations {
    class MXFP4 final : public Codec {
        private:
            using MQ = Mln::Sdk::Codec;
            static constexpr int64_t Group = 32;
            static constexpr std::array<float, 8> Magnitudes{0.0f, 0.5f, 1.0f, 1.5f,
                                                              2.0f, 3.0f, 4.0f, 6.0f};

            static MQ::Scheme default_scheme() {
                return MQ::Scheme{.scope = MQ::Scope::Constant,
                                  .lifetime = MQ::Lifetime::Immutable,
                                  .update = MQ::Update::None};
            }

            static std::uint8_t scale(float maximum) {
                if (maximum == 0.0f)
                    return 127;
                const int exponent = static_cast<int>(std::ceil(std::log2(maximum / 6.0f)));
                return static_cast<std::uint8_t>(std::clamp(exponent + 127, 0, 254));
            }

            static float scale_value(std::uint8_t exponent) {
                return std::ldexp(1.0f, static_cast<int>(exponent) - 127);
            }

            static std::uint8_t encode_value(float value, float block_scale) {
                const bool negative = std::signbit(value);
                const float magnitude = std::abs(value) / block_scale;
                std::size_t selected = 0;
                float error = std::numeric_limits<float>::infinity();
                for (std::size_t index = 0; index < Magnitudes.size(); ++index) {
                    const float candidate = std::abs(magnitude - Magnitudes[index]);
                    if (candidate < error) {
                        error = candidate;
                        selected = index;
                    }
                }
                return static_cast<std::uint8_t>(selected | (negative && selected ? 8 : 0));
            }

        public:
            MXFP4() { name = "MXFP4"; }

            bool supports(const Weight &weight) const override {
                return supports(weight, default_scheme());
            }

            bool supports(const Weight &weight, const MQ::Scheme &) const override {
                return weight.shape.size() == 2 && weight.shape[0] > 0 && weight.shape[1] > 0 &&
                       weight.shape[1] % Group == 0;
            }

            Tensor decode(Operations &operations, const Weight &weight, DType dtype) override {
                return decode(operations, weight, default_scheme(), dtype);
            }

            Tensor decode(Operations &operations, const Weight &weight, const MQ::Scheme &scheme,
                          DType dtype) override {
                if (!supports(weight, scheme))
                    throw std::invalid_argument("MXFP4: unsupported Scheme or shape");
                const int64_t rows = weight.shape[0];
                const int64_t groups = weight.shape[1] / Group;
                const std::vector<int64_t> blocked{rows, groups, Group};
                Tensor codes = operations.insert<Functional::Const>(
                    Weight{weight.name + ".q", blocked}, false, DType::UInt4);
                Tensor scales = operations.insert<Functional::Const>(
                    Weight{weight.name + ".scale", {rows, groups}}, false, DType::UInt8);
                Tensor decoded = operations.insert<Functional::Map>(
                    std::vector<Functional::Map::Operand>{{std::move(codes), DType::UInt4,
                                                           {0, 1, 2}},
                                                          {std::move(scales), DType::UInt8,
                                                           {0, 1}}},
                    blocked, dtype, [dtype](Operations &body, std::span<const Tensor> arguments) {
                        Tensor code = body.insert<Functional::Convert>(arguments[0],
                                                                       DType::UInt32);
                        Tensor magnitude_code = body.insert<Functional::BitwiseAnd>(
                            code, Common::scalar(body, int64_t{7}, DType::UInt32));
                        Tensor magnitude = Common::scalar(body, 0.0, dtype);
                        for (std::size_t index = 1; index < Magnitudes.size(); ++index) {
                            Tensor equal = body.insert<Functional::Equal>(
                                magnitude_code,
                                Common::scalar(body, static_cast<int64_t>(index),
                                               DType::UInt32));
                            magnitude = body.insert<Functional::Select>(
                                std::move(equal), Common::scalar(body, Magnitudes[index], dtype),
                                std::move(magnitude));
                        }
                        Tensor sign = body.insert<Functional::BitwiseAnd>(
                            code, Common::scalar(body, int64_t{8}, DType::UInt32));
                        Tensor negative = body.insert<Functional::Equal>(
                            std::move(sign), Common::scalar(body, int64_t{8}, DType::UInt32));
                        Tensor negated = body.insert<Functional::Subtract>(
                            Common::scalar(body, 0.0, dtype), magnitude);
                        magnitude = body.insert<Functional::Select>(
                            std::move(negative), std::move(negated), std::move(magnitude));

                        Tensor exponent = body.insert<Functional::Convert>(arguments[1],
                                                                           DType::UInt32);
                        exponent = body.insert<Functional::ShiftLeftLogical>(
                            std::move(exponent), Common::scalar(body, int64_t{23}, DType::UInt32));
                        Tensor block_scale = body.insert<Functional::BitcastConvert>(
                            std::move(exponent), DType::Float32, std::vector<int64_t>{});
                        block_scale = Common::convert_if_needed(body, std::move(block_scale),
                                                                DType::Float32, dtype);
                        return body.insert<Functional::Multiply>(std::move(magnitude),
                                                                 std::move(block_scale));
                    });
                return operations.insert<Functional::Reshape>(std::move(decoded), weight.shape);
            }

            std::vector<MQ::Parameter::Component>
            encode(std::span<const float> values, const Weight &weight,
                   const MQ::Scheme &scheme) const override {
                if (!supports(weight, scheme) ||
                    static_cast<int64_t>(values.size()) != Common::element_count(weight))
                    throw std::invalid_argument("MXFP4: invalid Scheme, shape, or value count");
                Common::require_finite(values, name);
                std::vector<std::uint8_t> codes((values.size() + 1) / 2, 0);
                std::vector<std::uint8_t> scales(values.size() / Group);
                for (std::size_t group = 0; group < scales.size(); ++group) {
                    const auto block = values.subspan(group * Group, Group);
                    float maximum = 0.0f;
                    for (const float value : block)
                        maximum = std::max(maximum, std::abs(value));
                    scales[group] = scale(maximum);
                    const float multiplier = scale_value(scales[group]);
                    for (std::size_t index = 0; index < block.size(); ++index) {
                        const std::uint8_t encoded = encode_value(block[index], multiplier);
                        const std::size_t output = group * Group + index;
                        if ((output & 1) == 0)
                            codes[output / 2] = encoded;
                        else
                            codes[output / 2] |= static_cast<std::uint8_t>(encoded << 4);
                    }
                }
                return {{".q", std::move(codes)}, {".scale", std::move(scales)}};
            }
    };
}
