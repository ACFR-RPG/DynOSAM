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

/*******************************************************************************
 * MIT License
 *
 * Copyright (c) 2019 Toni Rosinol
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 *all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *******************************************************************************/

/********************************************************************************
 Copyright 2017 Autonomous Systems Lab, ETH Zurich, Switzerland
   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at
       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
*********************************************************************************/

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "dynosam_processing/ThreadSafeImuBuffer.hpp"
#include "dynosam_sensors/ImuMeasurements.hpp"

namespace dyno {

// stamps in these tests are in seconds
static Timestamp Sec(double s) { return Timestamp::fromSeconds(s); }

TEST(ThreadsafeImuBuffer, PopFromEmptyBuffer) {
  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);
  // Pop from empty buffer.
  Timestamps imu_timestamps(1, 2);
  ImuAccGyrs imu_measurements(6, 2);
  {
    dyno::ThreadsafeImuBuffer::QueryResult success =
        buffer.getImuDataBtwTimestamps(Sec(50), Sec(100), &imu_timestamps,
                                       &imu_measurements);
    EXPECT_EQ(success, ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
    EXPECT_EQ(0u, imu_timestamps.size());
    EXPECT_EQ(0u, imu_measurements.size());
  }
  {
    dyno::ThreadsafeImuBuffer::QueryResult success =
        buffer.getImuDataBtwTimestamps(Sec(50), Sec(100), &imu_timestamps,
                                       &imu_measurements, true);
    EXPECT_EQ(success, ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
    EXPECT_EQ(0u, imu_timestamps.size());
    EXPECT_EQ(0u, imu_measurements.size());
  }
  {
    dyno::ThreadsafeImuBuffer::QueryResult success =
        buffer.getImuDataInterpolatedUpperBorder(
            Sec(50), Sec(100), &imu_timestamps, &imu_measurements);
    EXPECT_EQ(success, ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
    EXPECT_EQ(0u, imu_timestamps.size());
    EXPECT_EQ(0u, imu_measurements.size());
  }
  {
    dyno::ThreadsafeImuBuffer::QueryResult success =
        buffer.getImuDataInterpolatedBorders(Sec(50), Sec(100), &imu_timestamps,
                                             &imu_measurements);
    EXPECT_EQ(success, ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
    EXPECT_EQ(0u, imu_timestamps.size());
    EXPECT_EQ(0u, imu_measurements.size());
  }
}

TEST(ThreadsafeImuBuffer, LinearInterpolate) {
  ImuAccGyr y;
  dyno::ThreadsafeImuBuffer::linearInterpolate(
      Sec(10), ImuAccGyr::Constant(10.0), Sec(20), ImuAccGyr::Constant(50.0),
      Sec(15), &y);
  EXPECT_EQ(y, ImuAccGyr::Constant(30.0));
}

TEST(ThreadsafeImuBuffer, getImuDataBtwTimestamps) {
  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);
  buffer.addMeasurement(Sec(10), ImuAccGyr::Constant(10.0));
  buffer.addMeasurement(Sec(15), ImuAccGyr::Constant(15.0));
  buffer.addMeasurement(Sec(20), ImuAccGyr::Constant(20.0));
  buffer.addMeasurement(Sec(25), ImuAccGyr::Constant(25.0));
  buffer.addMeasurement(Sec(30), ImuAccGyr::Constant(30.0));
  buffer.addMeasurement(Sec(40), ImuAccGyr::Constant(40.0));
  buffer.addMeasurement(Sec(50), ImuAccGyr::Constant(50.0));

  Timestamps imu_timestamps;
  ImuAccGyrs imu_measurements;
  dyno::ThreadsafeImuBuffer::QueryResult result;

  // Test aligned getter.
  result = buffer.getImuDataBtwTimestamps(Sec(20), Sec(30), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 1);
  EXPECT_EQ(imu_measurements.cols(), 1);
  EXPECT_EQ(imu_timestamps(0), Sec(25));
  EXPECT_EQ(imu_measurements.col(0)(0), 25.0);

  // Test aligned getter, but asking for lower bound
  result = buffer.getImuDataBtwTimestamps(Sec(20), Sec(30), &imu_timestamps,
                                          &imu_measurements, true);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 2);
  EXPECT_EQ(imu_measurements.cols(), 2);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);

  // Test unaligned getter (no lower/upper-interpolation).
  result = buffer.getImuDataBtwTimestamps(Sec(19), Sec(31), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 3);
  EXPECT_EQ(imu_measurements.cols(), 3);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(30));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 30.0);

  // Test unaligned getter but asking for lower bound.
  result = buffer.getImuDataBtwTimestamps(Sec(19), Sec(31), &imu_timestamps,
                                          &imu_measurements, true);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 3);
  EXPECT_EQ(imu_measurements.cols(), 3);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(30));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 30.0);

  // Fail: query out of upper bound.
  result = buffer.getImuDataBtwTimestamps(Sec(40), Sec(51), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
  result = buffer.getImuDataBtwTimestamps(Sec(60), Sec(61), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);

  // Fail: query out of lower bound.
  result = buffer.getImuDataBtwTimestamps(Sec(-1), Sec(20), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);
  result = buffer.getImuDataBtwTimestamps(Sec(-20), Sec(-10), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);

  // Query in between two values: return nothing.
  result = buffer.getImuDataBtwTimestamps(Sec(21), Sec(24), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(
      result,
      dyno::ThreadsafeImuBuffer::QueryResult::kTooFewMeasurementsAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 0);
  EXPECT_EQ(imu_measurements.cols(), 0);
  result = buffer.getImuDataBtwTimestamps(Sec(21), Sec(24), &imu_timestamps,
                                          &imu_measurements, true);
  EXPECT_EQ(
      result,
      dyno::ThreadsafeImuBuffer::QueryResult::kTooFewMeasurementsAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 0);
  EXPECT_EQ(imu_measurements.cols(), 0);

  // Query right between two values: return nothing.
  result = buffer.getImuDataBtwTimestamps(Sec(20), Sec(25), &imu_timestamps,
                                          &imu_measurements);
  EXPECT_EQ(
      result,
      dyno::ThreadsafeImuBuffer::QueryResult::kTooFewMeasurementsAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 0);
  EXPECT_EQ(imu_measurements.cols(), 0);

  // Query right between two values but ask for lower bound: return lower bound.
  result = buffer.getImuDataBtwTimestamps(Sec(20), Sec(25), &imu_timestamps,
                                          &imu_measurements, true);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 1);
  EXPECT_EQ(imu_measurements.cols(), 1);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
}

TEST(ThreadsafeImuBuffer, getImuDataInterpolatedBorders) {
  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);
  buffer.addMeasurement(Sec(10), ImuAccGyr::Constant(10.0));
  buffer.addMeasurement(Sec(15), ImuAccGyr::Constant(15.0));
  buffer.addMeasurement(Sec(20), ImuAccGyr::Constant(20.0));
  buffer.addMeasurement(Sec(25), ImuAccGyr::Constant(25.0));
  buffer.addMeasurement(Sec(30), ImuAccGyr::Constant(30.0));
  buffer.addMeasurement(Sec(40), ImuAccGyr::Constant(40.0));
  buffer.addMeasurement(Sec(50), ImuAccGyr::Constant(50.0));

  Timestamps imu_timestamps;
  ImuAccGyrs imu_measurements;
  dyno::ThreadsafeImuBuffer::QueryResult result;

  // Test aligned getter (no-interpolation, only border values).
  result = buffer.getImuDataInterpolatedBorders(
      Sec(20), Sec(30), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 3);
  EXPECT_EQ(imu_measurements.cols(), 3);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(30));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 30.0);

  // Test aligned getter (no-interpolation).
  result = buffer.getImuDataInterpolatedBorders(
      Sec(20), Sec(40), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 4);
  EXPECT_EQ(imu_measurements.cols(), 4);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(30));
  EXPECT_EQ(imu_timestamps(3), Sec(40));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 30.0);
  EXPECT_EQ(imu_measurements.col(3)(0), 40.0);

  // Test unaligned getter (lower/upper-interpolation).
  result = buffer.getImuDataInterpolatedBorders(
      Sec(19), Sec(21), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 3);
  EXPECT_EQ(imu_measurements.cols(), 3);
  EXPECT_EQ(imu_timestamps(0), Sec(19));
  EXPECT_EQ(imu_timestamps(1), Sec(20));
  EXPECT_EQ(imu_timestamps(2), Sec(21));
  EXPECT_EQ(imu_measurements.col(0)(0), 19.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 21.0);

  // Fail: query out of upper bound.
  result = buffer.getImuDataInterpolatedBorders(
      Sec(40), Sec(51), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
  result = buffer.getImuDataInterpolatedBorders(
      Sec(60), Sec(61), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);

  // Fail: query out of lower bound.
  result = buffer.getImuDataInterpolatedBorders(
      Sec(-1), Sec(20), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);
  result = buffer.getImuDataInterpolatedBorders(
      Sec(-20), Sec(-10), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);

  // Query between two values: return the border values.
  result = buffer.getImuDataInterpolatedBorders(
      Sec(21), Sec(29), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 3);
  EXPECT_EQ(imu_measurements.cols(), 3);
  EXPECT_EQ(imu_timestamps(0), Sec(21));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(29));
  EXPECT_EQ(imu_measurements.col(0)(0), 21.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 29.0);
}

TEST(ThreadsafeImuBuffer, getImuDataInterpolatedUpperBorder) {
  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);
  buffer.addMeasurement(Sec(10), ImuAccGyr::Constant(10.0));
  buffer.addMeasurement(Sec(15), ImuAccGyr::Constant(15.0));
  buffer.addMeasurement(Sec(20), ImuAccGyr::Constant(20.0));
  buffer.addMeasurement(Sec(25), ImuAccGyr::Constant(25.0));
  buffer.addMeasurement(Sec(30), ImuAccGyr::Constant(30.0));
  buffer.addMeasurement(Sec(40), ImuAccGyr::Constant(40.0));
  buffer.addMeasurement(Sec(50), ImuAccGyr::Constant(50.0));

  Timestamps imu_timestamps;
  ImuAccGyrs imu_measurements;
  dyno::ThreadsafeImuBuffer::QueryResult result;

  // Test aligned getter (no-interpolation).
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(20), Sec(40), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 4);
  EXPECT_EQ(imu_measurements.cols(), 4);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(25));
  EXPECT_EQ(imu_timestamps(2), Sec(30));
  EXPECT_EQ(imu_timestamps(3), Sec(40));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(2)(0), 30.0);
  EXPECT_EQ(imu_measurements.col(3)(0), 40.0);

  // Test unaligned getter (only upper-interpolation).
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(19), Sec(21), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 2);
  EXPECT_EQ(imu_measurements.cols(), 2);
  EXPECT_EQ(imu_timestamps(0), Sec(20));
  EXPECT_EQ(imu_timestamps(1), Sec(21));
  EXPECT_EQ(imu_measurements.col(0)(0), 20.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 21.0);

  // Fail: query out of upper bound.
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(40), Sec(51), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(60), Sec(61), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNotYetAvailable);

  // Fail: query out of lower bound.
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(9), Sec(20), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(-20), Sec(-10), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result,
            dyno::ThreadsafeImuBuffer::QueryResult::kDataNeverAvailable);

  // Query in between two values: return too few measurements available.
  // even if asked to interpolate, there are no measurements in between
  // given timestamps.
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(21), Sec(24), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(
      result,
      dyno::ThreadsafeImuBuffer::QueryResult::kTooFewMeasurementsAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 0);
  EXPECT_EQ(imu_measurements.cols(), 0);

  // Query with only one value inside interval:
  // return the interpolated border value for upper border only,
  // and one measurement
  result = buffer.getImuDataInterpolatedUpperBorder(
      Sec(21), Sec(29), &imu_timestamps, &imu_measurements);
  EXPECT_EQ(result, dyno::ThreadsafeImuBuffer::QueryResult::kDataAvailable);
  EXPECT_EQ(imu_timestamps.cols(), 2);
  EXPECT_EQ(imu_measurements.cols(), 2);
  EXPECT_EQ(imu_timestamps(0), Sec(25));
  EXPECT_EQ(imu_timestamps(1), Sec(29));
  EXPECT_EQ(imu_measurements.col(0)(0), 25.0);
  EXPECT_EQ(imu_measurements.col(1)(0), 29.0);
}

//// Disabled because CppUnitTests does not support Expect DEATH.
// TEST(ThreadsafeImuBuffer, DeathOnAddDataNotIncreasingTimestamp) {
//  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);
//
//  ImuAccGyr imu_measurement;
//  imu_measurement.setRandom();
//
//  buffer.addMeasurement(0u, imu_measurement);
//  buffer.addMeasurement(10u, imu_measurement);
//  //EXPECT_DEATH(buffer.addMeasurement(9u, imu_measurement), "^");
//}

TEST(ThreadsafeImuBuffer, TestAddMeasurements) {
  const size_t kNumMeasurements = 10;
  dyno::ThreadsafeImuBuffer buffer(kInfiniteBufferLength);

  // Create IMU measurements and fill buffer.
  Timestamps imu_timestamps_groundtruth(1, kNumMeasurements);
  ImuAccGyrs imu_measurements_groundtruth(6, kNumMeasurements);

  for (size_t idx = 0; idx < kNumMeasurements; ++idx) {
    Timestamp timestamp = Sec(static_cast<double>(idx) * 4.3);
    ImuAccGyr imu_measurement;
    imu_measurement.setConstant(idx);
    imu_timestamps_groundtruth(idx) = timestamp;
    imu_measurements_groundtruth.col(idx) = imu_measurement;
  }
  buffer.addMeasurements(imu_timestamps_groundtruth,
                         imu_measurements_groundtruth);
}

}  // namespace dyno
