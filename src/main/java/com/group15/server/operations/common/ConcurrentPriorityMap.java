package com.group15.server.operations.common;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.PriorityBlockingQueue;

public class ConcurrentPriorityMap<K, V extends Comparable<V>> {
    private final ConcurrentHashMap<K, V> map = new ConcurrentHashMap<>();
    private final PriorityBlockingQueue<Map.Entry<K, V>> priorityQueue = new PriorityBlockingQueue<>(100,
            Map.Entry.comparingByValue());

    public void put(K key, V value) {
        map.put(key, value);
        priorityQueue.offer(Map.entry(key, value));
        //Log.debug("Added new job queue to map.");
    }

    public V get(K key) {
        return map.get(key);
    }

    public List<Map.Entry<K, V>> getOrderedEntries() {
        //Log.debug("Requested ordered entries from priority map");
        List<Map.Entry<K, V>> sortedList = new ArrayList<>(priorityQueue);
        sortedList.sort(Map.Entry.comparingByValue());
        //Log.debug("Sorted list : " + sortedList.toString());
        return sortedList;
    }

    public void remove(K key) {
        V value = map.remove(key);
        if (value != null) {
            priorityQueue.remove(Map.entry(key, value));
        }
    }
}
