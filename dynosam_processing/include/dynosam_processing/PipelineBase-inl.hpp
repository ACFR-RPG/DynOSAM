/*
 *   Copyright (c) 2023 ACFR-RPG, University of Sydney, Jesse Morris
 (jesse.morris@sydney.edu.au)
 *   All rights reserved.

 *   Permission is hereby granted, free of charge, to any person obtaining a
 copy
 *   of this software and associated documentation files (the "Software"), to
 deal
 *   in the Software without restriction, including without limitation the
 rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:

 *   The above copyright notice and this permission notice shall be included in
 all
 *   copies or substantial portions of the Software.

 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE
 *   SOFTWARE.
 */

#pragma once

#include "dynosam_common/utils/Timing.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_processing/PipelineBase.hpp"

namespace dyno {

template <typename INPUT, typename OUTPUT>
void PipelineModule<INPUT, OUTPUT>::registerOnProcessCallback(
    const OnProcessCallback& callback) {
  CHECK(callback);
  on_process_callbacks_.push_back(callback);
}

template <typename INPUT, typename OUTPUT>
void PipelineModule<INPUT, OUTPUT>::emitProcessCallbacks(
    const InputConstSharedPtr& input_packet,
    const OutputConstSharedPtr& output_packet) {
  for (OnProcessCallback callbacks : on_process_callbacks_) {
    callbacks(input_packet, output_packet);
  }
}

template <typename INPUT, typename OUTPUT>
void PipelineModule<INPUT, OUTPUT>::registerOutputQueue(
    OutputQueue* output_queue) {
  output_handler_.registerQueue(output_queue);
}

template <typename INPUT, typename OUTPUT>
void PipelineModule<INPUT, OUTPUT>::registerOutputCallback(
    OutputCallback output_callback) {
  output_handler_.registerCallback(output_callback);
}

// SIMOPipelineModule///////////////

template <typename INPUT, typename OUTPUT>
typename SIMOPipelineModule<INPUT, OUTPUT>::InputConstSharedPtr
SIMOPipelineModule<INPUT, OUTPUT>::getInputPacket() {
  typename Base::InputConstSharedPtr input = nullptr;

  bool queue_state;
  if (parallel_run_) {
    queue_state = input_queue->popBlocking(input);
  } else {
    queue_state = input_queue->pop(input);
  }

  if (queue_state) {
    return input;
  } else {
    LOG_IF_EVERY_N(WARNING, !Base::isShutdown() && !hasWork() && VLOG_IS_ON(50),
                   100)
        << "Module: " << Base::moduleName() << " - didn't return an output.";
    return nullptr;
  }
}

template <typename INPUT, typename OUTPUT>
void SIMOPipelineModule<INPUT, OUTPUT>::shutdownQueues() {
  input_queue->shutdown();
}

template <typename INPUT, typename OUTPUT>
bool SIMOPipelineModule<INPUT, OUTPUT>::hasWork() const {
  return !input_queue->isShutdown() && !input_queue->empty();
}

}  // namespace dyno
