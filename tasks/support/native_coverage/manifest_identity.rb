# frozen_string_literal: true

module NativeCoverage
  # A manifest must agree with independently retrieved GitHub metadata and logs.
  class ManifestIdentity
    def initialize(manifest, selection, context, checkout)
      @manifest = manifest
      @selection = selection
      @context = context
      @checkout = checkout
    end

    def check!
      raise Error, 'Unsupported manifest schema' unless @manifest['schema_version'] == 1
      raise Error, 'Report was measured from an unverified or dirty checkout' unless @manifest['dirty'] == false
      unless @checkout && @manifest['checkout_sha'] == @checkout
        raise Error, 'Checkout identity cannot be verified from job logs'
      end

      verify_github!
      verify_event!
    end

    private

    def verify_github!
      expected = { 'repository' => @context.repository, 'run_id' => @selection.run.fetch('id').to_s,
                   'run_attempt' => @selection.attempt.to_s, 'event_name' => @selection.run.fetch('event') }
      return if expected.all? { |key, value| @manifest.fetch('github')[key] == value }

      raise Error, 'Manifest does not match selected run/attempt'
    end

    def verify_event!
      if @selection.run['event'] == 'pull_request'
        head = @manifest.fetch('github').fetch('pull_request').fetch('head_sha')
        raise Error, 'PR head disagrees with run metadata' unless head == @selection.run['head_sha']
      elsif @checkout != @selection.run['head_sha']
        raise Error, 'Checkout disagrees with run metadata'
      end
    end
  end
end
