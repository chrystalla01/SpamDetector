package com.group15.server.operations.common;

import java.util.concurrent.Callable;
import java.util.concurrent.locks.ReentrantReadWriteLock;

public interface Operation<T> extends Callable<T>{
    void supplyReadWriteLock(ReentrantReadWriteLock lock);
    
    void cleanClose();
}
