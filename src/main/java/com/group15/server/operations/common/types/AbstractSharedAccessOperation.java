package com.group15.server.operations.common.types;

import com.group15.server.operations.common.AbstractOperation;

/**
 * Definition of an operation on the server which can be executed right away as
 * it doesn't need to acquire an exclusive lock on any resouces. For example,
 * this could be a read operation on the user database.
 */
public abstract class AbstractSharedAccessOperation<T> extends AbstractOperation<T>{

    @Override
    public T call(){
        super.acquireReadLock();
        T result;
        try {
            result = callHook();
        } finally {
            super.releaseReadLock();
        }
        return result;
    }

    abstract protected T callHook();



}
