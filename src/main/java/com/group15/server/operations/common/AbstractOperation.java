package com.group15.server.operations.common;

import java.util.concurrent.locks.ReentrantReadWriteLock;

public abstract class AbstractOperation<T> implements Operation<T>{

    @Override
    abstract public T call() throws Exception;

    /**
     * Cleanly closes the operation at its current point of execution
     */
    abstract public void cleanClose();
    volatile protected boolean runnableFinished = false;
    volatile private boolean isClosing = false;

    protected void markAsClosing(){
        isClosing = true;
    }

    /**
     * Can be used for checking whether an operation is closing so nothing else can be submitted to it if an outside thread is meant to have access to it
     * @return whether an operation is waiting to be cleanly closed
     */
    protected boolean isClosing(){
        return isClosing;
    }

    protected ReentrantReadWriteLock readWriteLock;

    @Override
    public void supplyReadWriteLock(ReentrantReadWriteLock lock){
        this.readWriteLock = lock;
    }

    public void acquireReadLock(){
        this.readWriteLock.readLock();
    }

    public void acquireWriteLock(){
        this.readWriteLock.writeLock();
    }

    public void releaseReadLock(){
        this.readWriteLock.readLock().unlock();
    }

    public void releaseWriteLock(){
        this.readWriteLock.writeLock().unlock();
    }

}
