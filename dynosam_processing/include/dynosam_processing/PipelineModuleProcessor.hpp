/*
 *   Copyright (c) 2024 ACFR-RPG, University of Sydney, Jesse Morris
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

#include <glog/logging.h>

#include "dynosam_common/ModuleBase.hpp"
#include "dynosam_common/utils/Diagnostics.hpp"
#include "dynosam_common/utils/Spinner.hpp"
#include "dynosam_processing/PipelineBase.hpp"

namespace dyno {

/**
 * @brief A SIMO (Single-in-multi-out) pipeline module that processes a data
 * module.
 *
 * This defines the a basic pipeline (which connects to 1 or more pipelines via
 * threadsafe queues), processes data via a module (also tempalated on INPUT and
 * OUTPUT) and sends the data to the output queues.
 *
 * Output queues may be attached by This::registerOutputQueue
 * and data is taken from the InputQueue, recquired by construction.
 *
 * See SIMOPipelineModule and MIMOPipelineModule in PipelineBase.hpp for more
 * derived functions.
 *
 * @tparam INPUT
 * @tparam OUTPUT
 */
template <typename INPUT, typename OUTPUT>
class PipelineModuleProcessor : public SIMOPipelineModule<INPUT, OUTPUT>,
                                public DiagnosticTaskRunner {
 public:
  using Input = INPUT;
  using Output = OUTPUT;
  using Base = SIMOPipelineModule<Input, Output>;
  using BaseMIMO = typename Base::Base;

  using This = PipelineModuleProcessor<Input, Output>;
  using typename Base::InputConstSharedPtr;
  using typename Base::InputQueue;
  using typename Base::OutputConstSharedPtr;
  using typename Base::OutputQueue;
  using typename Base::OutputRegistra;

  DYNO_POINTER_TYPEDEFS(This)

  using Module = ModuleBase<Input, Output>;
  using ModulePtr = std::shared_ptr<Module>;

  explicit PipelineModuleProcessor(const std::string& module_name,
                                   InputQueue* input_queue, ModulePtr module)
      : Base(module_name, CHECK_NOTNULL(input_queue)),
        module_(CHECK_NOTNULL(module)) {}

  virtual ~PipelineModuleProcessor() = default;

  inline OutputConstSharedPtr process(
      const InputConstSharedPtr& input) override {
    return module_->spinOnce(CHECK_NOTNULL(input));
  }

  bool run(DiagnosticsStatus& status) override {
    status.level = DiagnosticsStatus::Okay;
    status.name = this->moduleName();
    status.hardware_id = "none";

    auto timing_stats = this->constructTimingStats();
    status.add("spin [ms]", timing_stats.spin_ms);
    status.add("spin [hz]", timing_stats.spin_hz);

    if (timing_stats.get_input_packet_ms)
      status.add("input packet [ms]", timing_stats.get_input_packet_ms.value());
    if (timing_stats.process_ms)
      status.add("module process [ms]", timing_stats.process_ms.value());
    if (timing_stats.push_packet_ms)
      status.add("push packet [ms]", timing_stats.push_packet_ms.value());

    return true;
  }

 protected:
  ModulePtr module_;
};

// class PipelineSpinner
// {
// public:
//   template<typename DERIVED_PIPELINE>
//   explicit PipelineSpinner(DERIVED_PIPELINE& pipeline)
//     : impl_(std::make_unique<ImplT<DERIVED_PIPELINE>>(pipeline))
//   {
//     static_assert(
//       std::is_base_of<PipelineBase, DERIVED_PIPELINE>::value,
//       "DERIVED_PIPELINE must derive from PipelineBase");
//   }

//   PipelineSpinner(const PipelineSpinner&) = delete;
//   PipelineSpinner& operator=(const PipelineSpinner&) = delete;

//   PipelineSpinner(PipelineSpinner&&) = delete;
//   PipelineSpinner& operator=(PipelineSpinner&&) = delete;

//   ~PipelineSpinner() noexcept
//   {
//     shutdown();
//   }

//   void start()
//   {
//     if (shutdown_ || spinner_) {
//       return;
//     }

//     spinner_ = impl_->makeSpinner();
//   }

//   void shutdown() noexcept
//   {
//     if (shutdown_) {
//       return;
//     }

//     shutdown_ = true;

//     // Shut down the pipeline first.
//     try {
//       impl_->shutdownPipeline();
//     } catch (...) {
//       // Destruction and shutdown must not propagate exceptions.
//     }

//     // Then shut down and release the spinner.
//     if (spinner_) {
//       try {
//         spinner_->shutdown();
//       } catch (...) {
//         // Destruction and shutdown must not propagate exceptions.
//       }

//       spinner_.reset();
//     }
//   }

// private:
//   struct Impl
//   {
//     virtual ~Impl() = default;

//     virtual Spinner::UniquePtr makeSpinner() const = 0;
//     virtual void shutdownPipeline() = 0;
//   };

//   template<typename DERIVED_PIPELINE>
//   struct ImplT final : Impl
//   {
//     explicit ImplT(DERIVED_PIPELINE& pipeline)
//       : pipeline_(&pipeline)
//     {}

//     Spinner::UniquePtr makeSpinner() const override
//     {
//       return std::make_unique<dyno::Spinner>(
//         [pipeline = pipeline_] {
//           pipeline->spin();
//         },
//         pipeline_->moduleName() + "-spinner");
//     }

//     void shutdownPipeline() override
//     {
//       pipeline_->shutdown();
//     }

//     DERIVED_PIPELINE* pipeline_;
//   };

// private:
//   std::unique_ptr<Impl> impl_;
//   Spinner::UniquePtr spinner_;

//   bool shutdown_{false};
// };

// class PipelineSpinnerContainer
// {
// public:
//   PipelineSpinnerContainer() = default;

//   PipelineSpinnerContainer(const PipelineSpinnerContainer&) = delete;
//   PipelineSpinnerContainer& operator=(const PipelineSpinnerContainer&) =
//   delete;

//   PipelineSpinnerContainer(PipelineSpinnerContainer&&) = delete;
//   PipelineSpinnerContainer& operator=(PipelineSpinnerContainer&&) = delete;

//   ~PipelineSpinnerContainer() noexcept
//   {
//     shutdown();
//   }

//   template<typename DERIVED_PIPELINE>
//   PipelineSpinner& add(DERIVED_PIPELINE& pipeline)
//   {
//     if (shutdown_) {
//       throw std::logic_error(
//         "Cannot add a pipeline to a shut-down PipelineSpinnerContainer");
//     }

//     auto spinner = std::make_unique<PipelineSpinner>(pipeline);

//     auto& result = *spinner;
//     spinners_.push_back(std::move(spinner));

//     return result;
//   }

//   void start()
//   {
//     if (shutdown_ || started_) {
//       return;
//     }

//     try {
//       // Start in insertion order.
//       for (auto& spinner : spinners_) {
//         spinner->start();
//       }

//       started_ = true;
//     } catch (...) {
//       // Roll back partial startup in reverse order.
//       shutdown();
//       throw;
//     }
//   }

//   void shutdown() noexcept
//   {
//     if (shutdown_) {
//       return;
//     }

//     shutdown_ = true;

//     // Shutdown in reverse insertion order.
//     for (auto it = spinners_.rbegin(); it != spinners_.rend(); ++it) {
//       (*it)->shutdown();
//     }

//     spinners_.clear();
//     started_ = false;
//   }

//   std::size_t size() const noexcept
//   {
//     return spinners_.size();
//   }

// private:
//   std::vector<std::unique_ptr<PipelineSpinner>> spinners_;

//   bool started_{false};
//   bool shutdown_{false};
// };

}  // namespace dyno
