/*
 *   Copyright (c) 2023 Jesse Morris
 *   All rights reserved.
 */
#pragma once

#include <glog/logging.h>

#include <atomic>
#include <chrono>  // std::chrono::
#include <exception>
#include <functional>  // for function
#include <memory>
#include <string>
#include <thread>   // std::this_thread::sleep_for
#include <utility>  // for move
#include <vector>

#include "dynosam_common/utils/Macros.hpp"
#include "dynosam_common/utils/TimingStats.hpp"
#include "dynosam_processing/ThreadSafeQueue.hpp"

namespace dyno {

class PipelineBase {
 public:
  DYNO_POINTER_TYPEDEFS(PipelineBase)

  struct ExceptionShutdownContext {
    //! Exception that caused the shutdown
    std::exception e;
    //! Name of the pipeline that was shutdown
    std::string name;
  };

  // Timing Reported in milliseconds
  // Computed as average over sliding window
  // from Statistics
  struct SpinTimingStats {
    double spin_ms{0.0};
    double spin_hz{0.0};
    std::optional<double> get_input_packet_ms{};
    std::optional<double> process_ms{};
    std::optional<double> push_packet_ms{};
  };

  struct ReturnCode {
    enum Code {
      SUCCESS,
      IS_SHUTDOWN,
      OUTPUT_PUSH_FAILURE,
      PROCESSING_FAILURE,
      GET_PACKET_FAILURE
    };

    Code code_;

    ReturnCode() {}
    ReturnCode(Code code) : code_(code) {}
    explicit ReturnCode(int val) : code_(static_cast<Code>(val)) {}

    ReturnCode& operator=(Code code) {
      this->code_ = code;
      return *this;
    }
    operator Code() const { return code_; }
    operator bool() const { return code_ == Code::SUCCESS; }
  };

  using OnPipelineFailureCallback = std::function<void(ReturnCode)>;
  using OnPipelineExceptionCallback =
      std::function<void(const ExceptionShutdownContext&)>;

  PipelineBase(const std::string& module_name) : timing_names_(module_name) {}

  virtual ~PipelineBase() = default;
  /**
   * @brief Spins the pipeline via continuous calls to spinOnce until the
   * pipeline is shutdown.
   *
   * Blocking call
   *
   * @return true
   * @return false
   */
  bool spin();

  /**
   * @brief Returns true if the pipeline is currently processing data or if
   * these is still data to process. Checks is_thread_working_ and the
   * overwritten hasWork() function
   *
   * @return true
   * @return false
   */
  bool isWorking() const;

  /**
   * @brief Returns true if the pipeline has been shutdown by shutdown().
   *
   * @return true
   * @return false
   */
  inline bool isShutdown() const { return is_shutdown_; }

  /**
   * @brief Returns the given module name (for identifcation and debug printing)
   *
   * @return std::string
   */
  inline const std::string& moduleName() const { return timing_names_.module; }

  SpinTimingStats constructTimingStats() const {
    return timing_names_.constructTimingStats();
  }

  virtual void shutdown();

  /**
   * @brief Registers a callback to be triggered if spinOnce returns an invalid
   * return code
   *
   * @param callback_ const OnPipelineFailureCallback&
   */
  void registerOnFailureCallback(const OnPipelineFailureCallback& callback_);

  /**
   * @brief Registers a callback to be triggered if spinOnce encounters an
   * exception, upon which the pipeline will be shut dow.
   *
   * @param func const OnPipelineExceptionCallback&
   */
  void registerOnExceptionCallback(const OnPipelineExceptionCallback& func);

  /**
   * @brief Virtual function that should shutdown all associated queues.
   * Generally this should shutdown input queues
   *
   */
  virtual void shutdownQueues() = 0;

  /**
   * @brief Virtual function that should check if (any of the) input queues have
   * work to do
   *
   * @return true
   * @return false
   */
  virtual bool hasWork() const = 0;

  /**
   * @brief Processes for one iteration of the pipeline.
   *
   * Pulls data from registetered input queues and sends the data to some output
   * queues. Called by spin().
   *
   * @return PipelineReturnStatus
   */
  virtual ReturnCode spinOnce() = 0;

 protected:
  struct TimingNaming {
    TimingNaming(const std::string& _module_name);
    const std::string module;
    const std::string input_packet_wrapped;
    const std::string process_wrapped;
    const std::string output_timing_wrapped;

    inline utils::ChronoTimingStats inputPacketTimer() const {
      return utils::ChronoTimingStats{module + "." + input_packet_wrapped,
                                      intermediate_timing_glog_verbosity};
    }
    inline utils::ChronoTimingStats processTimer() const {
      return utils::ChronoTimingStats{module + "." + process_wrapped,
                                      intermediate_timing_glog_verbosity};
    }
    inline utils::ChronoTimingStats outputTiming() const {
      return utils::ChronoTimingStats{module + "." + output_timing_wrapped,
                                      intermediate_timing_glog_verbosity};
    }

    SpinTimingStats constructTimingStats() const;

    // log timing explicitly if VLOG >= value
    static constexpr int intermediate_timing_glog_verbosity = 5;
  };

  const TimingNaming timing_names_;
  std::atomic_bool is_thread_working_{false};

 private:
  void notifyFailures(const ReturnCode& result);

 protected:
  void emitOnExceptionCallbacks(const ExceptionShutdownContext& context) const;

 private:
  std::vector<OnPipelineFailureCallback> on_failure_callbacks_;
  std::vector<OnPipelineExceptionCallback> on_exception_callbacks_;
  //! Thread related members.
  std::atomic_bool is_shutdown_{false};
};

/**
 * @brief Defines type alias's for a single type (e.g INPUT or OUTPUT)
 * which will be used within a PipelineModule.
 *
 * Defines the type, a shared_ptr to a const type and a ThreadsafeQueue using
 * the const ptr type
 *
 * @tparam TYPE
 */
template <typename TYPE>
struct PipelineTypeTraits {
  using Type = TYPE;
  using TypeConstSharedPtr = std::shared_ptr<const Type>;
  using TypeQueue = ThreadsafeQueue<TypeConstSharedPtr>;
  using TypeCallback = std::function<void(const TypeConstSharedPtr&)>;
};

template <typename INPUT>
class PipelineModuleCommon : public PipelineBase {
 public:
  using InputTypeTraits = PipelineTypeTraits<INPUT>;
  using InputConstSharedPtr = typename InputTypeTraits::TypeConstSharedPtr;

  using ReturnCode = PipelineBase::ReturnCode;

  PipelineModuleCommon(const std::string& module_name)
      : PipelineBase(module_name) {}

 protected:
  virtual InputConstSharedPtr getInputPacket() = 0;

  template <typename ProcessFn, typename PushFn, typename CallbackFn>
  ReturnCode spinOnceImpl(ProcessFn&& process, PushFn&& push,
                          CallbackFn&& callbacks) {
    if (isShutdown()) {
      return ReturnCode::IS_SHUTDOWN;
    }

    is_thread_working_ = false;
    InputConstSharedPtr input = getInputPacket();
    is_thread_working_ = true;

    if (!input) {
      is_thread_working_ = false;
      return ReturnCode::GET_PACKET_FAILURE;
    }

    try {
      // specalised case to check if the output of ProcessFn is void
      // in this case we do not forward anything to an output queue becuase
      // there is nothing to send!
      if constexpr (std::is_void_v<
                        std::invoke_result_t<ProcessFn, InputConstSharedPtr>>) {
        std::forward<ProcessFn>(process)(input);
      } else {
        auto output = std::forward<ProcessFn>(process)(input);

        if (!output) {
          is_thread_working_ = false;
          return ReturnCode::PROCESSING_FAILURE;
        }

        if (!std::forward<PushFn>(push)(output)) {
          LOG_EVERY_N(WARNING, 100)
              << "Module: " << this->moduleName() << " - Output push failed.";

          is_thread_working_ = false;
          return ReturnCode::OUTPUT_PUSH_FAILURE;
        }

        std::forward<CallbackFn>(callbacks)(input, output);
      }
    } catch (const std::exception& e) {
      // log the message here: ExceptionShutdownContext stores a sliced copy
      // (std::exception) so its what() no longer carries the original message
      LOG(ERROR) << "Module " << this->moduleName()
                 << " caught exception during processing: " << e.what()
                 << ". Shutting down!";

      this->shutdown();
      this->emitOnExceptionCallbacks(
          ExceptionShutdownContext{e, this->moduleName()});

      is_thread_working_ = false;
      return ReturnCode::PROCESSING_FAILURE;
    }

    is_thread_working_ = false;
    return ReturnCode::SUCCESS;
  }
};

template <typename PAYLOAD>
struct PipelineOutputHandler {
 public:
  using This = PipelineOutputHandler<PAYLOAD>;
  using Queue = typename PipelineTypeTraits<PAYLOAD>::TypeQueue;
  using Callback = typename PipelineTypeTraits<PAYLOAD>::TypeCallback;
  using OutputConstSharedPtr =
      typename PipelineTypeTraits<PAYLOAD>::TypeConstSharedPtr;

  void registerQueue(Queue* queue) {
    CHECK_NOTNULL(queue);
    output_queues_.push_back(queue);
  }

  void registerCallback(Callback callback) {
    CHECK_NOTNULL(callback);
    output_callbacks_.push_back(callback);
  }

  bool pushToOutput(const OutputConstSharedPtr& output_packet) const {
    auto tic_callbacks = utils::Timer::tic();
    //! We need to make our packet shared in order to send it to multiple
    //! other modules.
    //! Call all callbacks
    for (Queue* queue : output_queues_) {
      queue->push(output_packet);
    }
    for (Callback cb : output_callbacks_) {
      cb(output_packet);
    }

    static constexpr auto kTimeLimitCallbacks = std::chrono::milliseconds(10);
    auto callbacks_duration = utils::Timer::toc(tic_callbacks);
    LOG_IF(WARNING, callbacks_duration > kTimeLimitCallbacks)
        << "Pushing output packet to queues "
        << "are taking very long! Current latency: "
        << callbacks_duration.count() << " ms.";
    return true;
  }

 private:
  std::vector<Queue*> output_queues_;
  std::vector<Callback> output_callbacks_;
};

template <typename PAYLOAD>
struct QueueRegistra {
 public:
  using Handler = PipelineOutputHandler<PAYLOAD>;
  using Queue = typename Handler::Queue;
  using Callback = typename Handler::Callback;

  using This = QueueRegistra<PAYLOAD>;
  DYNO_POINTER_TYPEDEFS(This)

  QueueRegistra(Handler& handler) : handler_(handler) {}

  inline void registerQueue(Queue* queue) { handler_.registerQueue(queue); }

  inline void registerCallback(Callback callback) {
    handler_.registerCallback(callback);
  }

 private:
  Handler& handler_;
};

// functionally this is now just a MIMO
/**
 * @brief A PipelineModule is responsible for taking data from an input (or
 * input queues) processing it, and sending it to an output queue (or queues)
 *
 * The PipelineModule has several virtual functions used for processing which
 * are called when spinOnce() is called which should process one iteration of
 * the input data The call order is: input = getInputPacket() output =
 * process(input) pushOutputPacket(output)
 *
 * @tparam INPUT
 * @tparam OUTPUT
 */
template <typename INPUT, typename OUTPUT>
class PipelineModule : public PipelineModuleCommon<INPUT> {
 public:
  using Common = PipelineModuleCommon<INPUT>;

  using InputTypeTraits = PipelineTypeTraits<INPUT>;
  using InputConstSharedPtr = typename InputTypeTraits::TypeConstSharedPtr;
  using InputQueue = typename InputTypeTraits::TypeQueue;

  using OutputTypeTraits = PipelineTypeTraits<OUTPUT>;
  using OutputConstSharedPtr = typename OutputTypeTraits::TypeConstSharedPtr;
  using OutputQueue = typename OutputTypeTraits::TypeQueue;
  using OutputCallback = typename OutputTypeTraits::TypeCallback;

  using OutputRegistra = QueueRegistra<OUTPUT>;

  using OnProcessCallback = std::function<void(const InputConstSharedPtr&,
                                               const OutputConstSharedPtr&)>;

  PipelineModule(const std::string& module_name)
      : Common(module_name),
        output_registra_(std::make_shared<OutputRegistra>(output_handler_)) {}

  virtual ~PipelineModule() = default;

  PipelineBase::ReturnCode spinOnce() override {
    return this->spinOnceImpl(
        [this](const InputConstSharedPtr& input) { return process(input); },
        [this](const OutputConstSharedPtr& output) {
          return pushOutputPacket(output);
        },
        [this](const InputConstSharedPtr& input,
               const OutputConstSharedPtr& output) {
          emitProcessCallbacks(input, output);
        });
  }

  void registerOnProcessCallback(const OnProcessCallback& callback);
  void registerOutputQueue(OutputQueue* output_queue);
  void registerOutputCallback(OutputCallback output_callback);

  /**
   * @brief Constructs an output registra for the internal vector of output
   * queues Basically provides a way to add queues to the pipeline separate to
   * the pipeline itself. This is useful as the registra is only templated on
   * the OUTPUT so we can simply any external templating which only concerns
   * itself with output types
   *
   * @return typename QueueRegistra<OUTPUT>::Ptr
   */
  typename OutputRegistra::Ptr getOutputRegistra() { return output_registra_; }

 protected:
  virtual OutputConstSharedPtr process(const InputConstSharedPtr& input) = 0;

  inline virtual bool pushOutputPacket(
      const OutputConstSharedPtr& output_packet) const {
    return output_handler_.pushToOutput(output_packet);
  }

  using OutputHandler = PipelineOutputHandler<OUTPUT>;
  OutputHandler output_handler_;

  typename OutputRegistra::Ptr output_registra_;

 private:
  void emitProcessCallbacks(const InputConstSharedPtr& input_packet,
                            const OutputConstSharedPtr& output_packet);

  std::vector<OnProcessCallback> on_process_callbacks_;
};

/// @brief Declare a PipelineModule as a MIMO (as now it functionally behavaes
/// exactly like this) for backwards compatability
/// @tparam INPUT
/// @tparam OUTPUT
template <typename INPUT, typename OUTPUT>
using MIMOPipelineModule = PipelineModule<INPUT, OUTPUT>;

/** @brief SIMOPipelineModule Single Input Multiple Output (SIMO) pipeline
 * module.
 * Receives Input packets via a threadsafe queue, and sends output packets
 * to a list of registered callbacks with a specific signature.
 * This is useful when there are multiple modules expecting results from this
 * module.
 */
template <typename INPUT, typename OUTPUT>
class SIMOPipelineModule : public MIMOPipelineModule<INPUT, OUTPUT> {
 public:
  using This = SIMOPipelineModule<INPUT, OUTPUT>;
  using Base = MIMOPipelineModule<INPUT, OUTPUT>;

  DYNO_POINTER_TYPEDEFS(This)

  using typename Base::InputConstSharedPtr;
  using typename Base::InputQueue;
  using typename Base::OutputConstSharedPtr;
  using typename Base::OutputQueue;

  using Base::isShutdown;

  SIMOPipelineModule(const std::string& module_name, InputQueue* input_queue_,
                     bool parallel_run = false)
      : MIMOPipelineModule<INPUT, OUTPUT>(module_name),
        input_queue(CHECK_NOTNULL(input_queue_)),
        parallel_run_(parallel_run) {}

  This& parallelRun(bool parallel_run) {
    parallel_run_ = parallel_run;
    return *this;
  }

 protected:
  virtual InputConstSharedPtr getInputPacket() override;

  void shutdownQueues() override;

  //! Checks if the module has work to do (should check input queues are empty)
  bool hasWork() const override;

 protected:
  InputQueue* input_queue;
  std::atomic_bool parallel_run_;
};

template <typename INPUT, typename OUTPUT>
class FunctionalSIMOPipelineModule : public SIMOPipelineModule<INPUT, OUTPUT> {
 public:
  using Base = SIMOPipelineModule<INPUT, OUTPUT>;
  using typename Base::InputConstSharedPtr;
  using typename Base::InputQueue;
  using typename Base::OutputConstSharedPtr;
  using typename Base::OutputQueue;

  using ProcessFunc =
      std::function<OutputConstSharedPtr(const InputConstSharedPtr&)>;

  /**
   * @brief
   *
   * When constructing ProcessFunc the argument and return types must be
   explicit
   * e.g.
   * using VarPipeline = FunctionalSIMOPipelineModule<int, EmptyPayload>;
   * VarPipeline p("var_module", &input_queue,
      [](const VarPipeline::InputConstSharedPtr& var_ptr) ->
   VarPipeline::OutputConstSharedPtr { return
   std::make_shared<EmptyPayload>;
      });

      when defining the lambda.
   *
   * @param module_name
   * @param input_queue
   * @param func
   * @param parallel_run
   */
  FunctionalSIMOPipelineModule(const std::string& module_name,
                               InputQueue* input_queue, const ProcessFunc& func,
                               bool parallel_run = true)
      : Base(module_name, input_queue, parallel_run), func_(func) {}

  OutputConstSharedPtr process(const InputConstSharedPtr& input) override {
    return func_(input);
  }

 private:
  ProcessFunc func_;
};

struct EmptyPayload {
  DYNO_POINTER_TYPEDEFS(EmptyPayload)
};

// specalise some pipelines for the empty payload
template <>
struct PipelineOutputHandler<EmptyPayload> {
 public:
  using This = PipelineOutputHandler<EmptyPayload>;
  using Queue = typename PipelineTypeTraits<EmptyPayload>::TypeQueue;
  using Callback = typename PipelineTypeTraits<EmptyPayload>::TypeCallback;
  using OutputConstSharedPtr =
      typename PipelineTypeTraits<EmptyPayload>::TypeConstSharedPtr;

  void registerQueue(Queue*) {}

  void registerCallback(Callback) {}

  bool pushToOutput(const OutputConstSharedPtr&) const { return true; }
};

template <typename INPUT>
class PipelineModule<INPUT, EmptyPayload> : public PipelineModuleCommon<INPUT> {
 public:
  using Common = PipelineModuleCommon<INPUT>;
  using InputTypeTraits = PipelineTypeTraits<INPUT>;
  using InputConstSharedPtr = typename InputTypeTraits::TypeConstSharedPtr;
  using InputQueue = typename InputTypeTraits::TypeQueue;

  // Still unfortunately need to define the output types to adhere to the
  // reqreuiements of the SIMO/MIMO clases!
  using OutputTypeTraits = PipelineTypeTraits<EmptyPayload>;
  using OutputConstSharedPtr = typename OutputTypeTraits::TypeConstSharedPtr;
  using OutputQueue = typename OutputTypeTraits::TypeQueue;

  PipelineModule(const std::string& module_name) : Common(module_name) {}

  virtual ~PipelineModule() = default;

  PipelineBase::ReturnCode spinOnce() override {
    return this->spinOnceImpl(
        [this](const InputConstSharedPtr& input) { process(input); },
        [](const auto&) { return true; }, [](const auto&, const auto&) {});
  }

 protected:
  // The terminal implementation doesn't even instantiate an output packet.
  //  Its processing lambda returns void, so the helper takes the if constexpr
  //  branch that skips all output-related work.
  virtual void process(const InputConstSharedPtr& input) = 0;
};

template <typename INPUT>
class FunctionalSIMOPipelineModule<INPUT, EmptyPayload>
    : public SIMOPipelineModule<INPUT, EmptyPayload> {
 public:
  using Base = SIMOPipelineModule<INPUT, EmptyPayload>;
  using typename Base::InputConstSharedPtr;
  using typename Base::InputQueue;

  using ProcessFunc = std::function<void(const InputConstSharedPtr&)>;

  FunctionalSIMOPipelineModule(const std::string& module_name,
                               InputQueue* input_queue, const ProcessFunc& func,
                               bool parallel_run = true)
      : Base(module_name, input_queue, parallel_run), func_(func) {}

  void process(const InputConstSharedPtr& input) override { func_(input); }

 private:
  ProcessFunc func_;
};

}  // namespace dyno

#include "dynosam_processing/PipelineBase-inl.hpp"
