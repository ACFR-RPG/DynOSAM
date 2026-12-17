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

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "dynosam_processing/ThreadSafeTemporalBuffer.hpp"

namespace dyno {

// stamps in these tests are in seconds
static Timestamp Sec(double s) { return Timestamp::fromSeconds(s); }
struct TestData {
  explicit TestData(Timestamp time) : timestamp(time) {}
  TestData() = default;

  Timestamp timestamp;
};

TEST(ThreadsafeTemporalBuffer, testEqualsOverloading) {
  ThreadsafeTemporalBuffer<TestData> buffer_1(kInfiniteBufferLength);
  ThreadsafeTemporalBuffer<TestData> buffer_2(Sec(100));

  EXPECT_EQ(buffer_1.bufferLength(), kInfiniteBufferLength);
  EXPECT_EQ(buffer_2.bufferLength(), Sec(100));

  buffer_1.addValue(Sec(0), TestData(Sec(0)));
  buffer_1.addValue(Sec(1), TestData(Sec(1)));
  buffer_1.addValue(Sec(2), TestData(Sec(2)));

  EXPECT_EQ(buffer_1.size(), 3u);
  EXPECT_EQ(buffer_2.size(), 0u);

  buffer_2 = buffer_1;
  EXPECT_EQ(buffer_1.size(), 3u);
  EXPECT_EQ(buffer_2.size(), 3u);

  EXPECT_EQ(buffer_1.bufferLength(), kInfiniteBufferLength);
  EXPECT_EQ(buffer_2.bufferLength(), kInfiniteBufferLength);

  // change buffer1 and buffer 2 should not change
  buffer_1.addValue(Sec(3), TestData(Sec(3)));
  EXPECT_EQ(buffer_1.size(), 4u);
  EXPECT_EQ(buffer_2.size(), 3u);
}

TEST(ThreadsafeTemporalBuffer, testLagSizeInfinite) {
  ThreadsafeTemporalBuffer<TestData> buffer_(kInfiniteBufferLength);
  buffer_.addValue(Sec(0), TestData(Sec(0)));
  EXPECT_EQ(buffer_.size(), 1u);
  buffer_.addValue(Sec(1271839713), TestData(Sec(1271839713)));
  EXPECT_EQ(buffer_.size(), 2u);
  buffer_.addValue(Sec(10000), TestData(Sec(10000)));
  EXPECT_EQ(buffer_.size(), 3u);
}

TEST(ThreadsafeTemporalBuffer, testLagSize10) {
  ThreadsafeTemporalBuffer<TestData> buffer_(Sec(10));
  buffer_.addValue(Sec(0), TestData(Sec(0)));

  const Timestamp kMaxDelta = Sec(0.01);
  TestData retrieved_item;
  // check that we can retrieve this value now so wer can be sure we cannot
  // retrieve it later
  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(0), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0));

  EXPECT_EQ(buffer_.size(), 1u);
  buffer_.addValue(Sec(4.3), TestData(Sec(4.3)));
  EXPECT_EQ(buffer_.size(), 2u);
  buffer_.addValue(Sec(9.9), TestData(Sec(9.9)));
  EXPECT_EQ(buffer_.size(), 3u);

  // add time past the buffer -> this data should stay in the buffer but push
  // out the 0th value
  buffer_.addValue(Sec(10.3), TestData(Sec(10.3)));
  EXPECT_EQ(buffer_.size(), 3u);
  EXPECT_FALSE(
      buffer_.getNearestValueToTime(Sec(0), kMaxDelta, &retrieved_item));
  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(10.2999), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10.3));
}

class ThreadsafeTemporalBufferFixture : public ::testing::Test {
 public:
  ThreadsafeTemporalBufferFixture() : buffer_(kBufferLengthS) {}

 protected:
  virtual void SetUp() {}
  virtual void TearDown() {}  //
  void addValue(const TestData& data) {
    buffer_.addValue(data.timestamp, data);
  }

  static constexpr Timestamp kBufferLengthS{std::chrono::seconds(100)};
  ThreadsafeTemporalBuffer<TestData> buffer_;
};

TEST_F(ThreadsafeTemporalBufferFixture, SizeEmptyClearWork) {
  EXPECT_TRUE(buffer_.empty());
  EXPECT_EQ(buffer_.size(), 0u);

  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));
  EXPECT_TRUE(!buffer_.empty());
  EXPECT_EQ(buffer_.size(), 2u);

  buffer_.clear();
  EXPECT_TRUE(buffer_.empty());
  EXPECT_EQ(buffer_.size(), 0u);
}

TEST_F(ThreadsafeTemporalBufferFixture, GetValueAtTimeWorks) {
  addValue(TestData(Sec(3.1)));
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(0.004)));
  addValue(TestData(Sec(40.234)));

  TestData retrieved_item;
  EXPECT_TRUE(buffer_.getValueAtTime(Sec(3.1), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(3.1));

  EXPECT_TRUE(buffer_.getValueAtTime(Sec(0.004), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0.004));

  EXPECT_TRUE(!buffer_.getValueAtTime(Sec(40), &retrieved_item));

  EXPECT_TRUE(buffer_.getValueAtTime(Sec(3.1), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(3.1));

  EXPECT_TRUE(buffer_.getValueAtTime(Sec(40.234), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40.234));
}

TEST_F(ThreadsafeTemporalBufferFixture, GetNearestValueToTimeWorks) {
  addValue(TestData(Sec(3.00)));
  addValue(TestData(Sec(1.004)));
  addValue(TestData(Sec(6.32)));
  addValue(TestData(Sec(34)));

  TestData retrieved_item;
  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(3), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(3));

  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(0), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(1.004));

  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(16), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(6.32));

  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(34.432421), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(34));

  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(32), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(34));

  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(1232), &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(34));
}

TEST_F(ThreadsafeTemporalBufferFixture, GetNearestValueToTimeMaxDeltaWorks) {
  addValue(TestData(Sec(30)));
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));

  const Timestamp kMaxDelta = Sec(5);

  TestData retrieved_item;
  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(10), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      !buffer_.getNearestValueToTime(Sec(0), kMaxDelta, &retrieved_item));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(9), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(16), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(20));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(26), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(30));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(32), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(30));

  EXPECT_TRUE(
      !buffer_.getNearestValueToTime(Sec(36), kMaxDelta, &retrieved_item));

  buffer_.clear();
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(9), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(12), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(16), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(20));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(22), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(20));

  buffer_.clear();
  addValue(TestData(Sec(10)));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(6), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(14), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));

  EXPECT_TRUE(
      !buffer_.getNearestValueToTime(Sec(16), kMaxDelta, &retrieved_item));
}

TEST_F(ThreadsafeTemporalBufferFixture,
       GetNearestValueToTimeMaxDeltaSmallWorks) {
  addValue(TestData(Sec(0.05)));
  addValue(TestData(Sec(0.06)));
  addValue(TestData(Sec(0.057)));

  const Timestamp kMaxDelta = Sec(0.005);
  TestData retrieved_item;

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(0.05), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0.05));

  EXPECT_FALSE(buffer_.getNearestValueToTime(Sec(0.04), kMaxDelta,
                                             &retrieved_item));  //!

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(0.058), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0.057));

  EXPECT_FALSE(buffer_.getNearestValueToTime(Sec(0.066), kMaxDelta,
                                             &retrieved_item));  //!

  EXPECT_TRUE(
      buffer_.getNearestValueToTime(Sec(0.063), kMaxDelta, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0.06));

  Timestamp retrieved_timestamp;
  EXPECT_TRUE(buffer_.getNearestValueToTime(
      Sec(0.063), kMaxDelta, &retrieved_item, &retrieved_timestamp));
  EXPECT_EQ(retrieved_timestamp, Sec(0.06));

  buffer_.clear();
}

TEST_F(ThreadsafeTemporalBufferFixture, GetValueAtOrBeforeTimeWorks) {
  addValue(TestData(Sec(30)));
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));
  addValue(TestData(Sec(40)));

  TestData retrieved_item;
  Timestamp timestamp;

  EXPECT_TRUE(
      buffer_.getValueAtOrBeforeTime(Sec(40), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40));
  EXPECT_EQ(timestamp, Sec(40));

  EXPECT_TRUE(
      buffer_.getValueAtOrBeforeTime(Sec(50), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40));
  EXPECT_EQ(timestamp, Sec(40));

  EXPECT_TRUE(
      buffer_.getValueAtOrBeforeTime(Sec(15), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));
  EXPECT_EQ(timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getValueAtOrBeforeTime(Sec(10), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));
  EXPECT_EQ(timestamp, Sec(10));

  EXPECT_TRUE(
      !buffer_.getValueAtOrBeforeTime(Sec(5), &timestamp, &retrieved_item));
}

TEST_F(ThreadsafeTemporalBufferFixture, GetValueAtOrAfterTimeWorks) {
  addValue(TestData(Sec(30)));
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));
  addValue(TestData(Sec(40)));

  TestData retrieved_item;
  Timestamp timestamp;

  EXPECT_TRUE(
      buffer_.getValueAtOrAfterTime(Sec(10), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));
  EXPECT_EQ(timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getValueAtOrAfterTime(Sec(5), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10));
  EXPECT_EQ(timestamp, Sec(10));

  EXPECT_TRUE(
      buffer_.getValueAtOrAfterTime(Sec(35), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40));
  EXPECT_EQ(timestamp, Sec(40));

  EXPECT_TRUE(
      buffer_.getValueAtOrAfterTime(Sec(40), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40));
  EXPECT_EQ(timestamp, Sec(40));

  EXPECT_TRUE(
      !buffer_.getValueAtOrAfterTime(Sec(45), &timestamp, &retrieved_item));
}

TEST_F(ThreadsafeTemporalBufferFixture, GetOldestNewestValueWork) {
  TestData retrieved_item;
  EXPECT_TRUE(!buffer_.getOldestValue(&retrieved_item));
  EXPECT_TRUE(!buffer_.getNewestValue(&retrieved_item));

  addValue(TestData(Sec(30.4)));
  addValue(TestData(Sec(10.122)));
  addValue(TestData(Sec(20.6)));
  addValue(TestData(Sec(40.8)));

  Timestamp timestamp = Sec(0);
  EXPECT_TRUE(buffer_.getOldestValue(&retrieved_item, &timestamp));
  EXPECT_EQ(retrieved_item.timestamp, Sec(10.122));
  EXPECT_EQ(timestamp, Sec(10.122));

  EXPECT_TRUE(buffer_.getNewestValue(&retrieved_item, &timestamp));
  EXPECT_EQ(timestamp, Sec(40.8));
  EXPECT_EQ(retrieved_item.timestamp, Sec(40.8));
}

TEST_F(ThreadsafeTemporalBufferFixture, GetValuesBetweenTimesWorks) {
  addValue(TestData(Sec(10)));
  addValue(TestData(Sec(20)));
  addValue(TestData(Sec(30)));
  addValue(TestData(Sec(40)));
  addValue(TestData(Sec(50)));

  // Test aligned borders.
  /// When the user does not ask for the lower bound.
  /// Implicitly also checks that it is default behaviour.
  std::vector<TestData> values;
  EXPECT_TRUE(buffer_.getValuesBetweenTimes(Sec(10), Sec(50), &values));
  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].timestamp, Sec(20));
  EXPECT_EQ(values[1].timestamp, Sec(30));
  EXPECT_EQ(values[2].timestamp, Sec(40));

  // Test aligned borders.
  /// When the user does ask for the lower bound.
  EXPECT_TRUE(buffer_.getValuesBetweenTimes(Sec(10), Sec(50), &values, true));
  EXPECT_EQ(values.size(), 4u);
  EXPECT_EQ(values[0].timestamp, Sec(10));
  EXPECT_EQ(values[1].timestamp, Sec(20));
  EXPECT_EQ(values[2].timestamp, Sec(30));
  EXPECT_EQ(values[3].timestamp, Sec(40));

  // Test unaligned borders.
  /// When the user does not ask for the lower bound.
  /// Implicitly also checks that it is default behaviour.
  EXPECT_TRUE(buffer_.getValuesBetweenTimes(Sec(15), Sec(45), &values));
  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].timestamp, Sec(20));
  EXPECT_EQ(values[1].timestamp, Sec(30));
  EXPECT_EQ(values[2].timestamp, Sec(40));

  // Test unaligned borders.
  /// When the user does ask for the lower bound.
  EXPECT_TRUE(buffer_.getValuesBetweenTimes(Sec(15), Sec(45), &values));
  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].timestamp, Sec(20));
  EXPECT_EQ(values[1].timestamp, Sec(30));
  EXPECT_EQ(values[2].timestamp, Sec(40));

  // Test unsuccessful queries.
  // Lower border oob.
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(5), Sec(45), &values));
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(5), Sec(45), &values, true));
  // Higher border oob.
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(30), Sec(55), &values));
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(30), Sec(55), &values, true));
  EXPECT_TRUE(values.empty());

  // The method should check-fail when the buffer is empty.
  buffer_.clear();
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(10), Sec(50), &values));
  EXPECT_TRUE(!buffer_.getValuesBetweenTimes(Sec(10), Sec(50), &values, true));
  // EXPECT_DEATH(buffer_.getValuesBetweenTimes(Sec(40), Sec(30), &values),
  // "^");
}

TEST_F(ThreadsafeTemporalBufferFixture, MaintaingBufferLengthWorks) {
  addValue(TestData(Sec(0)));
  addValue(TestData(Sec(50)));
  addValue(TestData(Sec(100)));
  EXPECT_EQ(buffer_.size(), 3u);

  addValue(TestData(Sec(150)));
  EXPECT_EQ(buffer_.size(), 3u);

  TestData retrieved_item;
  EXPECT_TRUE(buffer_.getOldestValue(&retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(50));

  EXPECT_TRUE(buffer_.getNewestValue(&retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(150));
}

TEST_F(ThreadsafeTemporalBufferFixture, DeltetingValuesAtTimestampsWork) {
  addValue(TestData(Sec(12.4)));
  addValue(TestData(Sec(0.001)));
  addValue(TestData(Sec(56)));
  addValue(TestData(Sec(21)));

  TestData retrieved_item;
  Timestamp timestamp;

  EXPECT_TRUE(
      buffer_.getValueAtOrAfterTime(Sec(12.4), &timestamp, &retrieved_item));
  EXPECT_EQ(buffer_.size(), 4u);
  EXPECT_TRUE(buffer_.deleteValueAtTime(timestamp));
  EXPECT_TRUE(
      buffer_.getValueAtOrBeforeTime(Sec(12.4), &timestamp, &retrieved_item));
  EXPECT_EQ(retrieved_item.timestamp, Sec(0.001));
  EXPECT_FALSE(
      buffer_.getNearestValueToTime(Sec(12.2), Sec(1), &retrieved_item));
  EXPECT_EQ(buffer_.size(), 3u);

  // delete value using non-exact timestamp
  Timestamp stored_timestamp;
  EXPECT_TRUE(buffer_.getNearestValueToTime(Sec(59), Sec(4), &retrieved_item,
                                            &stored_timestamp));
  EXPECT_EQ(retrieved_item.timestamp, Sec(56));
  EXPECT_EQ(stored_timestamp, Sec(56));
  EXPECT_TRUE(buffer_.deleteValueAtTime(stored_timestamp));
  EXPECT_EQ(buffer_.size(), 2u);
}

TEST(ThreadsafeTemporalBuffer, LengthMustBePositiveOrInfinite) {
  EXPECT_NO_THROW(ThreadsafeTemporalBuffer<TestData>{kInfiniteBufferLength});
  EXPECT_NO_THROW(ThreadsafeTemporalBuffer<TestData>{Sec(0.001)});
  // 0 and other negatives are not "infinite": they are rejected
  EXPECT_THROW(ThreadsafeTemporalBuffer<TestData>{Sec(0)},
               std::invalid_argument);
  EXPECT_THROW(ThreadsafeTemporalBuffer<TestData>{Sec(-2)},
               std::invalid_argument);
}

}  // namespace dyno
