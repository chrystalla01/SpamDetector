package com.group15.server.operations.daemons.schedulers;

import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

import com.group15.server.operations.common.AbstractOperation;
import com.group15.server.operations.common.ConcurrentPriorityMap;
import com.group15.server.operations.common.Operation;
import com.group15.server.operations.common.OperationQueue;
import com.group15.server.operations.common.types.AbstractExclusiveAccessOperation;
import com.group15.server.utils.logger.Log;

public class RoundrobinScheduler extends AbstractOperation<Boolean> implements Scheduler{

    private final ConcurrentPriorityMap<String, OperationQueue<Operation<?>>> userQueues;
    private final ExecutorService workerPool;

    public RoundrobinScheduler(ConcurrentPriorityMap<String, OperationQueue<Operation<?>>> userQueues, ExecutorService workerPool){
        this.userQueues = userQueues;
        this.workerPool = workerPool;
    }

    private boolean running = true;

    private Lock lock = new ReentrantLock();
    private Condition daemonSleep = lock.newCondition();
    private volatile boolean daemonSleeping = false;

    // Global read-write lock for all worker threads to operate on. Supplied vie {@link Operation} interface
    private ReentrantReadWriteLock readWriteLock = new ReentrantReadWriteLock();


    private void roundrobinDaemon(){
        Log.info("Started roundrobin scheduler");
        while(running){
            boolean operationExecuted = false;
            // Iterates through each job queue in order, scheduling the first job in the queue
            lock.lock();
            try{
                for (Map.Entry<String, OperationQueue<Operation<?>>> entry : userQueues.getOrderedEntries()) {
                    if (!entry.getValue().isEmpty()) {
                        Operation<?> operation = entry.getValue().poll().getOperation();
                        operation.supplyReadWriteLock(readWriteLock);
                        Log.info("Sheduler processing tasks for : " + entry.getKey() + "; Current Operation : "
                                + operation.getClass().getSimpleName());
                                // TODO on write operations, a lock should be called here so the scheduling locks until ongoing reads are done and write is done
                        // If operation should have exclusive access, wait until it completes to
                        // continue submitting jobs
                        if (operation instanceof AbstractExclusiveAccessOperation) {
                            Future<?> future = workerPool.submit(operation);
                            try {
                                future.get();
                            } catch (InterruptedException e) {
                                e.printStackTrace();
                            } catch (ExecutionException e) {
                                e.printStackTrace();
                            }
                            operationExecuted = true;
                        }
                        // If operation is ok to share access to resources, simply submit it
                        else {
                            workerPool.submit(operation);
                            operationExecuted = true;
                        }
                    }
                }
                if (!operationExecuted) {
                    /*try {
                        daemonSleeping = true;
                        daemonSleep.await();
                    } catch (InterruptedException e) {
                        Log.error("Interrupted exception while scheduler sleeping : " + e.getMessage());
                    }*/
                } else {
                    operationExecuted = false;
                }
            }
            finally{
                lock.unlock();
            }
        }
        super.runnableFinished = true;
    }

    @Override
    public void cleanClose() {
        running = false;
        while(true){
            if(!super.runnableFinished){
                try{
                    Thread.sleep(100);
                } catch (InterruptedException e){
                    Log.error("Thread interrupted while waiting for " + this.getClass().getSimpleName() + " to cleanly close : " + e.getMessage());
                }
            } else {
                break; // exit out of waiting
            }
        }
    }

    @Override
    public Boolean call() throws Exception {
        try{
            roundrobinDaemon();
        } catch (Exception e){
            Log.debug("Roundrobin executor ran into an exception during execution loop : " + e.getMessage());
            e.printStackTrace();
            throw e;
        }
        return true;
    }

    @Override
    public void wakeup() {
        if(daemonSleeping){
            daemonSleep.signal();
            /*workerPool.submit(() -> {
                
            });*/
            daemonSleeping = false;
        }
    }
    
}
