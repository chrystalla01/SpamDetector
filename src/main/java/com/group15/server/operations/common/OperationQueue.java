package com.group15.server.operations.common;

import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantLock;

public class OperationQueue<T extends Operation<?>> extends LinkedBlockingQueue<OperationWrapper<T>> implements Comparable<OperationQueue<T>>{

    private Lock lock = new ReentrantLock();

    private int queuePriority; // This specifies the prioity of the first operation in line in the queue, which defines the priority of the users operations as a whole

    @Override
    public OperationWrapper<T> poll() {
        //Log.debug("Called queue poll");
        OperationWrapper<T> wrapper = super.poll();
        //Log.debug("Polled");
        lock.lock();
        try{
            if(peek() != null){
                queuePriority = peek().getPriority();
            } else {
                queuePriority = 999;
            }
        }
        finally {
            lock.unlock();
        }
        return wrapper;
    }

    @Override
    public boolean add(OperationWrapper<T> arg0) {
        boolean result = super.add(arg0);
        lock.lock();
        try{
            this.queuePriority = arg0.getPriority();
        } 
        finally {
            lock.unlock();    
        }
        //Log.debug("Added new element to job queue with priority : " + this.queuePriority);
        return result;
    }

    public int getQueuePriority(){
        return this.queuePriority;
    }

    @Override
    public int compareTo(OperationQueue<T> arg0) {
        return Integer.compare(queuePriority, arg0.getQueuePriority());
    }

}
