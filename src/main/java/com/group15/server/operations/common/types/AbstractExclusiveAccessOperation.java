package com.group15.server.operations.common.types;

import com.group15.server.operations.common.AbstractOperation;

/**
 * Definition of an operation that needs exclusive access to a resource at time
 * of operation. For example, this could be a database write or other
 * modification transaction, which would cause conflicts if done concurrently
 */
public abstract class AbstractExclusiveAccessOperation<T> extends AbstractOperation<T> {

    @Override
    public T call(){
        super.acquireWriteLock();
        T result;
        try{
            result = callHook();
        }
        finally {
            super.releaseWriteLock();
        }
        return result;
    }

    abstract protected T callHook();

}
