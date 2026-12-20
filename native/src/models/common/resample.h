#pragma once

#include <vector>

namespace tela::media {

struct ResampledAudio {
  int count = 0;
  int channels = 0;
  int rate = 0;
  std::vector<float> samples;
};

ResampledAudio resample_polyphase(const float* pcm, int count, int in_channels, int in_rate, int out_channels,
                                  int out_rate);

}
