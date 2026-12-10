package com.vibherpunk.wearable.protocol

/**
 * Thread-safe bounded FIFO queue that drops the oldest element on overflow
 * so real-time audio producers never block.
 */
class BoundedDropOldestQueue<T>(
    val capacity: Int,
) {
    init {
        require(capacity > 0) { "capacity must be > 0, got $capacity" }
    }

    data class OfferResult<T>(
        val dropped: T?,
        val currentSize: Int,
        val totalDropped: Long,
    )

    private val lock = Any()
    private val deque = ArrayDeque<T>(capacity)
    private var totalDroppedCount: Long = 0L

    fun offer(item: T): OfferResult<T> = synchronized(lock) {
        var dropped: T? = null
        if (deque.size >= capacity) {
            dropped = deque.removeFirst()
            totalDroppedCount += 1L
        }
        deque.addLast(item)
        OfferResult(
            dropped = dropped,
            currentSize = deque.size,
            totalDropped = totalDroppedCount,
        )
    }

    fun poll(): T? = synchronized(lock) {
        if (deque.isEmpty()) null else deque.removeFirst()
    }

    fun drain(maxItems: Int = Int.MAX_VALUE): List<T> = synchronized(lock) {
        if (deque.isEmpty() || maxItems <= 0) return emptyList()
        val count = minOf(maxItems, deque.size)
        val out = ArrayList<T>(count)
        repeat(count) {
            out.add(deque.removeFirst())
        }
        out
    }

    fun clear(): Unit = synchronized(lock) {
        deque.clear()
    }

    val size: Int
        get() = synchronized(lock) { deque.size }

    val droppedCount: Long
        get() = synchronized(lock) { totalDroppedCount }
}
